"""Select geometric or learned contact candidates in the simulator's metric frame."""
import numpy as np

from .cell_contract import SOURCE, TOP
from .geometry import outward_axis, point_and_normal, valid_depth


def source_candidates(depth, cam, rot, shift):
    ys,xs=np.mgrid[0:depth.shape[0]:4,0:depth.shape[1]:4]
    z=depth[ys,xs]
    mask=valid_depth(z)
    pix=np.column_stack((xs[mask],ys[mask]))
    p=cam.pixel_to_point(xs[mask],ys[mask],z[mask]).T@rot.T+shift
    select=(abs(p[:,0]-SOURCE[0])<.085)&(abs(p[:,1]-SOURCE[1])<.075)
    select&=(p[:,2]>TOP+.024)&(p[:,2]<TOP+.16)
    p,pix=p[select],pix[select]
    candidates=[]
    if len(p):
        high=p[:,2]>=np.median(p[:,2])-.007
        center=np.median(p[high,:2],axis=0)
        for i in np.argsort(np.linalg.norm(p[:,:2]-center,axis=1)):
            u,v=map(int,pix[i])
            if any(np.linalg.norm(np.asarray([u,v])-np.asarray(c["uv"]))<12 for c in candidates):
                continue
            try:
                pt,n=point_and_normal(depth,cam,u,v)
            except ValueError:
                continue
            n=rot@n
            if n[2]<.82:
                continue
            candidates.append(dict(uv=[u,v], xyz=(rot@pt+shift).tolist(), axis=(-n).tolist(), source="geometry"))
            if len(candidates)==5:
                break
    return candidates


def model_candidates(product, depth, camera, rot, shift):
    boxes = product["product_categories"]
    axis = product.get("learned_axis")
    candidates = []
    for candidate in product["candidates"][:5]:
        u, v = candidate["uv"]
        try:
            metric, n = point_and_normal(depth, camera, u, v)
            x = rot @ metric + shift
            if not (abs(x[0]-SOURCE[0]) < .13 and abs(x[1]-SOURCE[1]) < .12 and x[2] > TOP+.015):
                continue
            if not any(b["bbox"][0] <= u <= b["bbox"][2] and b["bbox"][1] <= v <= b["bbox"][3] for b in boxes):
                continue
            if axis is None:
                continue
            # The frozen API attaches its axis only to its first point.
            first = candidate is product["candidates"][0]
            vector = outward_axis(axis["axis_camera"], n) if first else -n
            if (rot @ vector)[2] > -.80:
                continue
            candidates.append(dict(uv=[u, v], xyz=x.tolist(), axis=(rot @ vector).tolist(),
                                   source="frozen_axis" if first else "frozen_point_surface_normal"))
        except (ValueError, KeyError):
            continue
    return candidates
