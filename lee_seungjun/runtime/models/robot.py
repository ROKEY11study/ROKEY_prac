"""Model definitions shared by frozen robot inference and training."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.ops import roi_align


MODELS = {"resnet18":models.ResNet18_Weights, "resnet34":models.ResNet34_Weights,
          "resnet50":models.ResNet50_Weights,"efficientnet_b0":models.EfficientNet_B0_Weights,
          "convnext_tiny":models.ConvNeXt_Tiny_Weights,"mobilenet_v3_large":models.MobileNet_V3_Large_Weights}


PIXELS=160


def encoder(name, freeze, weights):
    spec=MODELS[name].DEFAULT
    model=getattr(models,name)()
    model.load_state_dict(torch.load(weights/spec.url.rsplit("/",1)[-1],map_location="cpu",weights_only=True))
    if name.startswith("resnet"):
        dimensions=model.fc.in_features
        model.fc=nn.Identity()
        last=model.layer4
    else:
        linear=model.classifier[-1]
        dimensions=linear.in_features
        model.classifier[-1]=nn.Identity()
        last=model.features[-1]
    if freeze!="full":
        model.requires_grad_(False)
        if freeze=="partial":
            last.requires_grad_(True)
    return model,dimensions,last


class Transfer(nn.Module):
    def __init__(self,name,freeze,view,task,classes,weights):
        super().__init__()
        self.net,d,self.last=encoder(name,freeze,weights)
        self.freeze=freeze
        self.view=view
        self.aux=nn.Sequential(nn.Linear(6,32),nn.GELU()) if view.startswith("joints") else None
        self.head=nn.Sequential(nn.Linear(d*(2 if view.endswith("rgb_mask") else 1)+(32 if self.aux else 0),128),
                                nn.GELU(),nn.Linear(128,classes))
        self.register_buffer("mean",torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("std",torch.tensor([.229,.224,.225])[None,:,None,None])

    def train(self, mode=True):
        super().train(mode)
        if self.freeze!="full":
            self.net.eval()
            if mode and self.freeze=="partial":
                self.last.train()
        return self

    def forward(self,img,mask,box,found,q):
        rgb=img.float().div(255)
        if self.view=="roi":
            b=torch.cat((torch.arange(len(rgb),device=rgb.device,dtype=torch.float32)[:,None],box),1)
            region=roi_align(rgb,b,(PIXELS,PIXELS),sampling_ratio=1,aligned=True)
            rgb=torch.where(found[:,None,None,None],region,rgb)
        if "mask" in self.view:
            mask=F.interpolate(mask.float(),size=(PIXELS,PIXELS),mode="nearest").expand(-1,3,-1,-1)
        if self.view=="mask":
            rgb=mask
        both=self.view.endswith("rgb_mask")
        if both:
            rgb=torch.cat((rgb,mask))
        z=self.net(((rgb-self.mean)/self.std).contiguous(memory_format=torch.channels_last))
        if both:
            z=torch.cat(z.chunk(2),1)
        if self.aux:
            z=torch.cat((z,self.aux(q)),1)
        return self.head(z)


def model_for(width, classes, config):
    input_dim = width
    steps = []
    for hidden in config.get("widths", [config["width"]] * config["layers"]):
        steps.append(nn.Linear(input_dim, hidden))
        if config["norm"]:
            steps.append(nn.BatchNorm1d(hidden))
        steps.append(nn.ReLU() if config["activation"] == "relu" else nn.GELU())
        if config["dropout"]:
            steps.append(nn.Dropout(config["dropout"]))
        input_dim = hidden
    return nn.Sequential(*steps, nn.Linear(input_dim, classes))
