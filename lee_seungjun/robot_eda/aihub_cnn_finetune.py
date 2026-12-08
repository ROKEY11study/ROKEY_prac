"""Staged CNN transfer experiments on the existing video-group cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score, r2_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.ops import roi_align

from aihub_state_pairs import JOINTS

MODELS = {"resnet18":models.ResNet18_Weights, "resnet34":models.ResNet34_Weights,
          "resnet50":models.ResNet50_Weights,"efficientnet_b0":models.EfficientNet_B0_Weights,
          "convnext_tiny":models.ConvNeXt_Tiny_Weights,"mobilenet_v3_large":models.MobileNet_V3_Large_Weights}
VIEWS = ("rgb","roi","mask","rgb_mask","joints_rgb","joints_rgb_mask")
ELIGIBLE = {"action":VIEWS,"pose":VIEWS[:4]}
PIXELS=160


def resize(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((PIXELS,PIXELS),Image.Resampling.BILINEAR))


def pixels(frame, data_root, dest, workers):
    dest.mkdir(parents=True,exist_ok=True)
    ids=frame.frame_id.to_numpy(str)
    image_file=dest/"pixels.npy"
    keys_file=dest/"ids.npy"
    if image_file.exists() and keys_file.exists():
        if not np.array_equal(np.load(keys_file),ids):
            raise ValueError("Pixel cache manifest mismatch")
        return np.load(image_file,mmap_mode="r")
    np.save(keys_file,ids)
    buffer=np.lib.format.open_memmap(dest/"pixels.partial",mode="w+",dtype=np.uint8,
                                    shape=(len(ids),PIXELS,PIXELS,3))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,img in enumerate(pool.map(resize,(data_root/p for p in frame.image_path),chunksize=24)):
            buffer[i]=img
            if (i+1)%10000==0:
                print("Pixels",i+1,len(ids),flush=True)
    buffer.flush()
    (dest/"pixels.partial").rename(image_file)
    return np.load(image_file,mmap_mode="r")


def spatial(cache, frame):
    columns={key:[] for key in ["frame_id","mask_bits","detection_box","detection_found"]}
    for path in sorted(cache.glob("*.npz")):
        with np.load(path) as z:
            for key in columns:
                columns[key].append(z[key][:,0] if key=="mask_bits" else z[key])
    vals={k:np.concatenate(v) for k,v in columns.items()}
    index=pd.Index(vals["frame_id"]).get_indexer(frame.frame_id)
    if (index<0).any():
        raise ValueError("Mask/box cache missing frames")
    boxes=vals["detection_box"][index].copy()
    # Undo the letterbox applied to the stored detector predictions.
    raw=frame[["width","height"]].to_numpy(np.float32)
    scaled=np.round(raw*(640/raw.max(1,keepdims=True)))
    pad=np.floor((640-scaled)/2)
    boxes=(boxes-np.tile(pad,(1,2)))/np.tile(scaled,(1,2))*PIXELS
    return vals["mask_bits"][index], np.clip(boxes,0,PIXELS), vals["detection_found"][index]


class Samples(Dataset):
    def __init__(self, images, indices, masks, boxes, found, joints, target, view):
        self.images,self.indices,self.masks,self.boxes,self.found=images,indices,masks,boxes,found
        self.joints,self.target,self.view=joints,target,view

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,i):
        ix=self.indices[i]
        mask=self.masks[ix] if "mask" in self.view else np.empty(0,np.uint8)
        if len(mask):
            mask=np.unpackbits(mask).reshape(1,80,80)
        return (torch.from_numpy(self.images[ix].copy()).permute(2,0,1), mask,
                self.boxes[ix],self.found[ix],self.joints[ix],self.target[ix])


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


def plans(task):
    main="rgb" if task=="action" else "rgb_mask"
    combos=[("resnet18",r,main) for r in ("frozen","partial","full")]
    combos += [(name,"partial",main) for name in MODELS if name!="resnet18"]
    combos += [("resnet18","partial",view) for view in ELIGIBLE[task] if view!=main]
    return combos


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    frame=pd.read_parquet(args.manifest)
    groups={r:frame.role.eq(r).to_numpy() for r in ("train","val","test") if frame.role.eq(r).any()}
    images=pixels(frame,args.root,out/"pixels",args.workers)
    if args.pixels_only:
        return
    bits,boxes,found=spatial(args.cache,frame)
    joints=frame[JOINTS].to_numpy(np.float32)
    scaler=StandardScaler().fit(joints[groups["train"]])
    q=scaler.transform(joints)
    classes=sorted(frame.loc[groups["train"],"behavior"].unique())
    tasks=args.tasks
    for task in tasks:
        y=np.array([classes.index(v) for v in frame.behavior]) if task=="action" else q
        task_out=out/task
        task_out.mkdir(exist_ok=True)
        joblib.dump(scaler,task_out/"joint_scaler.joblib")
        if args.pilot_results:
            prior=pd.read_csv(args.pilot_results/task/"ranking.csv")
            best=prior.sort_values("validation",ascending=task!="action").iloc[0]
            combinations=list(dict.fromkeys([(best.backbone,best.freeze,best.view),
                                             (best.backbone,"frozen",best.view),
                                             ("resnet18","frozen","rgb" if task=="action" else "rgb_mask")]))
        else:
            combinations=plans(task)
        rows=[]
        for name,freeze,view in combinations:
            for seed in args.seeds:
                key=f"{name}_{freeze}_{view}_{seed}"
                target=task_out/key
                target.mkdir(exist_ok=True)
                if (target/"result.json").exists():
                    rows.append(json.loads((target/"result.json").read_text()))
                    continue
                torch.manual_seed(seed)
                net=Transfer(name,freeze,view,task,len(classes) if task=="action" else 6,args.weights).cuda()
                optimizer=torch.optim.AdamW([{"params":[p for p in net.net.parameters() if p.requires_grad],"lr":.00015},
                                             {"params":list(net.head.parameters())+([] if net.aux is None
                                              else list(net.aux.parameters())),"lr":.001}],weight_decay=.001)
                loss=nn.CrossEntropyLoss() if task=="action" else nn.HuberLoss(delta=1.)
                amp=torch.amp.GradScaler("cuda")
                loaders={r: DataLoader(Samples(images,np.flatnonzero(m),bits,boxes,found,q,y,view),
                                       batch_size=args.batch,shuffle=r=="train",num_workers=args.workers,
                                       pin_memory=True,persistent_workers=args.workers>0) for r,m in groups.items()}
                def evaluate(role):
                    net.eval()
                    predictions=[]
                    with torch.inference_mode(),torch.autocast("cuda",torch.float16):
                        for data in loaders[role]:
                            values=net(*(t.cuda(non_blocking=True) for t in data[:-1]))
                            predictions.append(values.float().cpu().numpy())
                    return np.concatenate(predictions)
                def value(role,p):
                    if task=="action":
                        return f1_score(y[groups[role]],p.argmax(1),average="macro")
                    actual=joints[groups[role]]
                    return float(np.abs(actual-scaler.inverse_transform(p)).mean())
                start=monotonic()
                torch.cuda.reset_peak_memory_stats()
                best=-float("inf") if task=="action" else float("inf")
                trace=[]
                resume_path=target/"resume.pt"
                start_epoch=1
                if resume_path.exists():
                    checkpoint=torch.load(resume_path,map_location="cpu",weights_only=True)
                    if checkpoint["epochs"] != args.epochs or checkpoint["batch"] != args.batch:
                        raise ValueError(f"Resume configuration changed: {target}")
                    net.load_state_dict(checkpoint["model"])
                    optimizer.load_state_dict(checkpoint["optimizer"])
                    amp.load_state_dict(checkpoint["amp"])
                    torch.set_rng_state(checkpoint["rng_cpu"])
                    torch.cuda.set_rng_state(checkpoint["rng_cuda"])
                    trace,best=checkpoint["trace"],checkpoint["best"]
                    start_epoch=len(trace)+1
                elif (target/"best.pt").exists():
                    (target/"best.pt").rename(target/"interrupted_best.pt")
                previous_seconds=trace[-1][3] if trace else 0.
                for epoch in range(start_epoch,args.epochs+1):
                    net.train()
                    total=torch.zeros((),device="cuda")
                    for data in loaders["train"]:
                        tensors=[t.cuda(non_blocking=True) for t in data]
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast("cuda",torch.float16):
                            l=loss(net(*tensors[:-1]),tensors[-1])
                        amp.scale(l).backward()
                        amp.step(optimizer)
                        amp.update()
                        total+=l.detach()*len(tensors[-1])
                    valid=value("val",evaluate("val"))
                    trace.append((epoch,float(total)/int(groups["train"].sum()),valid,
                                  previous_seconds+monotonic()-start))
                    if (valid>best if task=="action" else valid<best):
                        best=valid
                        torch.save(net.state_dict(),target/"best.partial")
                        (target/"best.partial").replace(target/"best.pt")
                    torch.save(dict(model=net.state_dict(),optimizer=optimizer.state_dict(),
                                    amp=amp.state_dict(),rng_cpu=torch.get_rng_state(),
                                    rng_cuda=torch.cuda.get_rng_state(),trace=trace,best=best,
                                    epochs=args.epochs,batch=args.batch),target/"resume.partial")
                    (target/"resume.partial").replace(resume_path)
                    print(task,key,"epoch",epoch,round(valid,5),flush=True)
                pd.DataFrame(trace,columns=["epoch","train_loss","validation","seconds"]).to_csv(
                    target/"curve.csv",index=False)
                row=dict(backbone=name,freeze=freeze,view=view,seed=seed,validation=best,
                         trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                         parameters=sum(p.numel() for p in net.parameters()),seconds=trace[-1][3],
                         cuda_mib=torch.cuda.max_memory_reserved()/2**20)
                (target/"result.json").write_text(json.dumps(row,indent=2))
                rows.append(row)
                print(task,key,round(best,5),flush=True)
                pd.DataFrame(rows).to_csv(task_out/"ranking.csv",index=False)
                del loaders
        pd.DataFrame(rows).to_csv(task_out/"ranking.csv",index=False)
        ranking=pd.DataFrame(rows).groupby(["backbone","freeze","view"]).validation.mean().sort_values(
            ascending=task!="action")
        name,freeze,view=ranking.index[0]
        (task_out/"lock.json").write_text(json.dumps(dict(backbone=name,freeze=freeze,view=view,
            classes=classes,seeds=args.seeds,validation=float(ranking.iloc[0])),ensure_ascii=False,indent=2))
        if "test" in groups:
            results=[]
            for row in rows:
                name,freeze,view,seed=[row[k] for k in ("backbone","freeze","view","seed")]
                target=task_out/f"{name}_{freeze}_{view}_{seed}"
                net=Transfer(name,freeze,view,task,len(classes) if task=="action" else 6,args.weights).cuda().eval()
                net.load_state_dict(torch.load(target/"best.pt",map_location="cpu",weights_only=True))
                loader=DataLoader(Samples(images,np.flatnonzero(groups["test"]),bits,boxes,found,q,y,view),
                                  batch_size=args.batch,num_workers=args.workers,pin_memory=True)
                start=monotonic()
                with torch.inference_mode(),torch.autocast("cuda",torch.float16):
                    p=np.concatenate([net(*(t.cuda(non_blocking=True) for t in b[:-1])).float().cpu().numpy()
                                      for b in loader])
                row.update(test=value("test",p),test_ms_per_image=1000*(monotonic()-start)/len(p))
                if task=="pose":
                    actual=joints[groups["test"]]
                    pred=scaler.inverse_transform(p)
                    row.update(test_rmse=float(np.square(actual-pred).mean()**.5),test_r2=r2_score(actual,pred))
                    pd.DataFrame(dict(joint=JOINTS,mae=np.abs(actual-pred).mean(0),
                        rmse=np.square(actual-pred).mean(0)**.5,r2=r2_score(actual,pred,multioutput="raw_values"))
                    ).to_csv(target/"test_joints.csv",index=False)
                np.save(target/"test_predictions.npy",p)
                results.append(row)
            pd.DataFrame(results).to_csv(task_out/"historical_test.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","root","cache","weights","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--tasks",nargs="+",choices=["action","pose"],default=["action","pose"])
    cli.add_argument("--pilot-results",type=Path)
    cli.add_argument("--pixels-only",action="store_true")
    cli.add_argument("--epochs",type=int,default=2)
    cli.add_argument("--batch",type=int,default=64)
    cli.add_argument("--workers",type=int,default=6)
    cli.add_argument("--seeds",nargs="+",type=int,default=[42])
    run(cli.parse_args())
