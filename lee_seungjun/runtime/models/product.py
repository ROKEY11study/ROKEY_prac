"""RGB-D and image model definitions shared by inference and training."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


def encoder(channels):
    return nn.Sequential(nn.Conv2d(channels,32,5,2,2),nn.BatchNorm2d(32),nn.SiLU(),
                         nn.Conv2d(32,64,3,2,1),nn.BatchNorm2d(64),nn.SiLU(),
                         nn.Conv2d(64,96,3,2,1),nn.BatchNorm2d(96),nn.SiLU())


class EarlyHead(nn.Module):
    def __init__(self, use_mask):
        super().__init__()
        self.use_mask = use_mask
        self.visual = encoder(6 if use_mask else 5)
        self.heatmap = nn.Conv2d(96, 1, 1)
        self.outcome = nn.Linear(96, 1)

    def forward(self, image, depth, mask):
        features = self.visual(torch.cat((image, depth, mask) if self.use_mask else (image, depth), dim=1))
        return self.outcome(features.mean((2, 3))).squeeze(1), self.heatmap(features).flatten(1)


class ROIHeatmap(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = encoder(6)
        self.head = nn.Sequential(nn.ConvTranspose2d(96, 32, 2, 2), nn.SiLU(), nn.Conv2d(32, 1, 1))

    def forward(self, inputs):
        return self.head(self.backbone(inputs))[:, 0]


class UNetLite(nn.Module):
    def __init__(self,n):
        super().__init__()
        def block(a,b):
            return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(),
                                 nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU())
        self.full=block(n,24)
        self.mid=block(24,48)
        self.low=block(48,64)
        self.up=block(112,48)
        self.last=nn.Sequential(block(72,24),nn.Conv2d(24,1,1))

    def forward(self,x):
        first=self.full(x)
        second=self.mid(F.max_pool2d(first,2))
        low=self.low(F.max_pool2d(second,2))
        up=self.up(torch.cat([second,F.interpolate(low,scale_factor=2)],1))
        return self.last(torch.cat([first,F.interpolate(up,scale_factor=2)],1))[:,0]


class SurfacePointNet(nn.Module):
    def __init__(self, use_pca):
        super().__init__()
        self.use_pca = use_pca
        self.encoder = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(67 if use_pca else 64, 48), nn.ReLU(), nn.Linear(48, 3))

    def forward(self, points, valid, baseline):
        encoded = self.encoder(points).masked_fill(~valid[..., None], -torch.inf).amax(dim=1)
        if self.use_pca:
            encoded = torch.cat((encoded, baseline), dim=1)
        result = self.head(encoded)
        return F.normalize(result + baseline if self.use_pca else result, dim=1)


def load_axis_ensemble(paths):
    models = []
    for path in paths:
        model = SurfacePointNet(False).eval()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        models.append(model)
    return models


def build(names, weights=None):
    model = resnet18()
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.fc = nn.Linear(model.fc.in_features, len(names))
    model.requires_grad_(False)
    model.layer4.requires_grad_(True)
    model.fc.requires_grad_(True)
    return model.cuda()
