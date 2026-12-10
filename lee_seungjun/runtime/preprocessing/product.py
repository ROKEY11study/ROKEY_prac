"""Product image, mask, heatmap, and local point-cloud transforms."""
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F


SIZE = 128


def normalized_crop(image, xyxy):
    """Return a normalized instance crop with the same image space at fit and inference."""
    x1, y1, x2, y2 = xyxy
    w, h = image.size
    margin_x, margin_y = .08 * (x2-x1), .08 * (y2-y1)
    x1, x2 = max(0, int(x1-margin_x)), min(w, int(np.ceil(x2+margin_x)))
    y1, y2 = max(0, int(y1-margin_y)), min(h, int(np.ceil(y2+margin_y)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Product region has no pixels")
    crop = image.crop((x1, y1, x2, y2))
    resized = ImageOps.pad(crop, (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=(114, 114, 114))
    return torch.from_numpy(np.array(resized)).permute(2, 0, 1)


def normalize(rgb):
    mean = rgb.new_tensor([.485, .456, .406], dtype=torch.float32)[None, :, None, None]
    std = rgb.new_tensor([.229, .224, .225], dtype=torch.float32)[None, :, None, None]
    return (rgb.float()/255-mean)/std


def roi_predictions(network, image, boxes, confidence):
    if not len(boxes):
        return np.empty(0, dtype=int), np.empty(0, dtype=float)
    patches = torch.stack([normalized_crop(image, box) for box in boxes]).cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        scores, labels = network(normalize(patches)).float().softmax(1).max(1)
    return labels.cpu().numpy(), scores.cpu().numpy() * confidence


def warp(mask, padding=.10):
    trans = np.zeros((len(mask), 6), dtype=np.float32)
    for i, image in enumerate(mask):
        ys, xs = np.nonzero(image)
        h, w = image.shape
        if not len(xs):
            trans[i] = [1, 0, 0, 0, 1, 0]
            continue
        x1, x2 = xs.min()/w, (xs.max()+1)/w
        y1, y2 = ys.min()/h, (ys.max()+1)/h
        dx, dy = max(x2-x1, .05)*padding, max(y2-y1, .05)*padding
        x1, x2, y1, y2 = max(0, x1-dx), min(1, x2+dx), max(0, y1-dy), min(1, y2+dy)
        trans[i] = [max(x2-x1, .01), 0, x1+x2-1, 0, max(y2-y1, .01), y1+y2-1]
    return torch.as_tensor(trans.reshape(-1, 2, 3))


def batch(inputs, mask, indices, depth_scale, size, transform=None):
    rgb = torch.as_tensor(inputs["rgb"][indices], device="cuda").permute(0, 3, 1, 2).float()/255
    depth = torch.as_tensor(inputs["depth"][indices], device="cuda").float()
    z = torch.stack(((depth/depth_scale).clamp(0, 3), depth.gt(0).float()), dim=1)
    region = torch.as_tensor(mask[indices], device="cuda").float()[:, None]
    if transform is None:
        return (F.interpolate(rgb, size=(size, size), mode="bilinear", align_corners=False),
                F.interpolate(z, size=(size, size), mode="nearest"),
                F.interpolate(region, size=(size, size), mode="nearest"))
    matrix = transform[indices].cuda()
    grid = F.affine_grid(matrix, (len(indices), 6, size, size), align_corners=False)
    return (F.grid_sample(rgb, grid, align_corners=False),
            F.grid_sample(z, grid, mode="nearest", align_corners=False),
            F.grid_sample(region, grid, mode="nearest", align_corners=False))


def points(logits, mask, k, transform=None, *, threshold=0., separation=1):
    side = logits.shape[-1]
    visible = F.adaptive_max_pool2d(mask, (side, side))[:, 0] > 0
    values = logits.float().masked_fill(~visible, -torch.inf).clone()
    if threshold:
        peak = logits.detach().float().masked_fill(~visible, -torch.inf).flatten(1).softmax(1).reshape_as(values)
        relative = peak / peak.amax(dim=(1,2), keepdim=True).clamp_min(1e-12)
        values.masked_fill_(relative < threshold, -torch.inf)
    sequence = []
    index = torch.arange(side, device=values.device)
    for _ in range(k):
        scores, j = values.flatten(1).max(1)
        x, y = j % side, j // side
        uv = torch.stack((x, y), dim=1).float().add(.5) / side
        if transform is not None:
            uv = (torch.bmm(transform[:, :, :2], (2*uv-1)[:, :, None]).squeeze(-1)+transform[:, :, 2]+1)/2
        uv = uv.masked_fill(~scores.isfinite()[:, None], torch.nan)
        sequence.append(uv)
        blocked = ((index[None, :, None]-y[:, None, None]).abs() <= separation) & (
            (index[None, None, :]-x[:, None, None]).abs() <= separation)
        values.masked_fill_(blocked, -torch.inf)
    return torch.stack(sequence, dim=1).cpu().numpy()


def point_output(net, x, kind):
    rgb, depth, mask = x
    if kind == "roi":
        return net(torch.cat(x, dim=1))
    return net(rgb, depth, mask)[1].reshape(-1, 16, 16)


def encode_cloud(points):
    local = points - points.mean(axis=0)
    scale = np.sqrt(np.square(local).sum(axis=1).mean())
    if not np.isfinite(scale) or scale <= 0:
        return None
    padded = np.zeros((160, 3), dtype=np.float32)
    padded[:len(local)] = local / scale
    return padded, np.arange(160) < len(local)


def one_model(network, voxels, support):
    device = next(network.parameters()).device
    voxels = torch.as_tensor(voxels, device=device)
    support = torch.as_tensor(support, device=device)
    return network(voxels, support, None)


def encode_region(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask.ravel(), False]))
    starts, ends = edges.reshape(-1, 2).T
    return {"shape": list(mask.shape), "positive_runs": np.c_[starts, ends - starts].tolist()}
