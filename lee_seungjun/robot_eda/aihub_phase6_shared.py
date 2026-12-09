"""Shared ResNet18 pilots for image state, behavior and observed transitions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align

from aihub_cnn_finetune import Transfer, encoder
from aihub_phase6_baseline import cache_rows, save
from aihub_state_pairs import JOINTS


class SharedRobot(nn.Module):
    def __init__(self,weights,classes,gated=False,uncertainty=False):
        super().__init__()
        self.backbone=encoder("resnet18","partial",weights)[0]
        self.mask_input=nn.Conv2d(1,3,1,bias=False)
        nn.init.zeros_(self.mask_input.weight)
        self.visual=nn.Sequential(nn.Linear(1024,192),nn.LayerNorm(192),nn.GELU())
        self.sensor=nn.Sequential(nn.Linear(12,64),nn.GELU(),nn.Linear(64,192))
        self.gate=nn.Linear(384,192) if gated else None
        self.pose=nn.Linear(192,12)
        self.embedding=nn.Linear(192,24)
        self.fused=nn.Sequential(nn.Linear(192,192),nn.GELU())
        self.action=nn.Linear(192,classes)
        self.delta=nn.Linear(192,6)
        self.failure=nn.Linear(192,2)
        self.log_weights=nn.Parameter(torch.zeros(7),requires_grad=uncertainty)
        self.register_buffer("mean",torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("std",torch.tensor([.229,.224,.225])[None,:,None,None])

    def train(self,mode=True):
        super().train(mode)
        self.backbone.eval()
        self.backbone.layer4.train(mode)
        return self

    def forward(self,rgb,mask,box,found,joints,available):
        x=self.backbone
        image=((rgb.float()/255-self.mean)/self.std+
               self.mask_input(F.interpolate(mask.float(),size=rgb.shape[-2:],mode="nearest")))
        z=x.layer3(x.layer2(x.layer1(x.maxpool(x.relu(x.bn1(x.conv1(image)))))))
        z=x.layer4(z)
        batch=torch.arange(len(z),device=z.device,dtype=torch.float32)[:,None]
        coords=torch.cat([batch,box.float()*z.shape[-1]/rgb.shape[-1]],dim=1)
        with torch.autocast("cuda",enabled=False):
            roi=roi_align(z.float(),coords,(2,2),sampling_ratio=2,aligned=True).mean((2,3))
        global_feature=z.mean((2,3))
        roi=torch.where(found[:,None],roi,global_feature)
        visual=self.visual(torch.cat([global_feature,roi],1))
        pose=self.pose(visual)
        state=pose[:,:6]
        sensor=self.sensor(torch.cat([torch.where(available,joints,state.detach()),available],1))
        joint_feature=sensor if self.gate is None else self.gate(torch.cat([visual,sensor],1)).sigmoid()*sensor
        fused=self.fused(visual+joint_feature)
        return dict(action=self.action(fused),pose=state,sigma=pose[:,6:].clamp(-4,4),
                    delta=self.delta(fused),failure=self.failure(fused),embedding=self.embedding(visual),
                    visual=visual)


def run(results,weights,output):
    output.mkdir(parents=True,exist_ok=True)
    source=results/"extension"
    frame=pd.read_parquet(source/"full_data/frames.parquet")
    ids=frame.frame_id.to_numpy(str)
    roles=frame.role.to_numpy()
    train=np.flatnonzero(roles=="train")
    val=np.flatnonzero(roles=="val")
    pixel=results/"followup/cnn_full/pixels"
    if not np.array_equal(ids,np.load(pixel/"ids.npy")):
        raise ValueError("Pixel cache mismatch")
    images=np.load(pixel/"pixels.npy",mmap_mode="r")
    q=frame[JOINTS].to_numpy(np.float32)
    qfit=StandardScaler().fit(q[train])
    qz=qfit.transform(q)
    pairs=pd.read_parquet(source/"pairs/pairs.parquet").query("role in ['train','val']")
    at=pd.Index(ids).get_indexer(pairs.frame_id_t)
    if (at<0).any() or len(np.unique(at))!=len(at):
        raise ValueError("Expected one future record per current frame")
    train_pairs=roles[at]=="train"
    target=pairs[[f"delta_{j}" for j in JOINTS]].to_numpy(np.float32)
    dfit=StandardScaler().fit(target[train_pairs])
    dz=np.zeros_like(q)
    dz[at]=dfit.transform(target)
    valid_pair=np.zeros(len(q),bool)
    valid_pair[at]=True
    future=np.zeros(len(q),np.float32)
    future[at]=pairs.next_failure.to_numpy(np.float32)
    labels,classes=pd.factorize(frame.behavior,sort=True)
    minority=list(classes).index("상품 이송 실패")
    failure=frame.behavior.isin(["상품 이송 실패","파지 실패"]).to_numpy(np.float32)
    joblib.dump(dict(joints=qfit,delta=dfit,classes=classes.tolist()),output/"scalers.joblib")
    relevant=np.r_[train,val]
    cache=cache_rows(source/"full_embedding",ids[relevant],("mask_bits","detection_box","detection_found"))
    # The original frozen detector supplies ROI coordinates for the cached development run.
    map_id=np.full(len(ids),-1)
    map_id[relevant]=np.arange(len(relevant))
    width=frame.iloc[relevant][["width","height"]].to_numpy(np.float32)
    scaled=np.round(width*640/width.max(1,keepdims=True))
    pad=np.floor((640-scaled)/2)
    box=np.clip((cache["detection_box"]-np.tile(pad,(1,2)))/np.tile(scaled,(1,2))*160,0,160)
    teacher_dir=results/"followup/cnn_full/action"
    teacher=Transfer("resnet18","partial","joints_rgb_mask","action",len(classes),weights).cuda().eval()
    teacher.load_state_dict(torch.load(teacher_dir/"resnet18_partial_joints_rgb_mask_42/best.pt",weights_only=True))
    teacher_scale=joblib.load(teacher_dir/"joint_scaler.joblib")

    def batch(idx):
        ix=map_id[idx]
        return (torch.from_numpy(images[idx].copy()).cuda().permute(0,3,1,2),
                torch.from_numpy(np.unpackbits(cache["mask_bits"][ix,0],axis=1).reshape(-1,1,80,80)).cuda(),
                torch.from_numpy(box[ix]).cuda(),torch.from_numpy(cache["detection_found"][ix]).cuda(),
                torch.from_numpy(qz[idx]).cuda())

    loss_names=("action","pose","delta","failure","future","geometry","kd")
    modes=("fixed","dropout","kd_dropout","gated_uncertainty_kd")
    rows=[]
    gradients=[]
    for seed in (42,43):
        generator=np.random.default_rng(seed)
        fit=generator.choice(train,12288,replace=False)
        extra=generator.choice(at[train_pairs],6144,replace=False)
        fit=np.unique(np.r_[fit,extra])
        teacher_path=output/f"teacher_{seed}.npz"
        if teacher_path.exists():
            with np.load(teacher_path) as data:
                if not np.array_equal(data["ids"],fit):
                    raise ValueError("Teacher frame index mismatch")
                teacher_scores=data["scores"]
        else:
            teacher_batches=[]
            with torch.inference_mode(),torch.autocast("cuda",torch.float16):
                for part in np.array_split(fit,int(np.ceil(len(fit)/96))):
                    *x,_=batch(part)
                    q_teacher=torch.from_numpy(teacher_scale.transform(q[part])).cuda()
                    teacher_batches.append(teacher(*x,q_teacher).float().cpu().numpy())
            teacher_scores=np.concatenate(teacher_batches)
            np.savez_compressed(teacher_path,ids=fit,scores=teacher_scores)
        teacher_map=dict(zip(fit,teacher_scores))
        for mode in modes:
            started=perf_counter()
            torch.manual_seed(seed)
            model=SharedRobot(weights,len(classes),mode.startswith("gated"),mode.startswith("gated")).cuda()
            opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=.001,weight_decay=.005)
            amp=torch.amp.GradScaler("cuda")
            path=output/f"{mode}_{seed}.pt"
            resume=output/f"{mode}_{seed}_resume.pt"
            first=0
            epochs=3
            if resume.exists():
                state=torch.load(resume,weights_only=True)
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["optimizer"])
                amp.load_state_dict(state["scaler"])
                first=state["epoch"]
            torch.cuda.reset_peak_memory_stats()
            for epoch in range(first,epochs):
                model.train()
                ordered=np.random.default_rng(seed+epoch).permutation(fit)
                for step,idx in enumerate(np.array_split(ordered,int(np.ceil(len(fit)/64)))):
                    im,mask,b,d,joints=batch(idx)
                    available=torch.ones_like(joints,dtype=torch.bool)
                    if mode!="fixed":
                        available &= torch.rand((len(idx),1),device="cuda")>.5
                        available &= torch.rand_like(joints)>.06
                        mask=mask*(torch.rand((len(idx),1,1,1),device="cuda")>.08)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",torch.float16):
                        z=model(im,mask,b,d,joints,available)
                        y=torch.as_tensor(labels[idx],device="cuda")
                        active=torch.as_tensor(valid_pair[idx],device="cuda")
                        qloss=(z["pose"]-joints).float()
                        if mode.startswith("gated"):
                            log_sigma=z["sigma"].float()
                            pl=(.5*qloss.square()*(-2*log_sigma).exp()+log_sigma).mean()
                        else:
                            pl=F.smooth_l1_loss(z["pose"],joints,beta=.5)
                        dl=F.huber_loss(z["delta"],torch.from_numpy(dz[idx]).cuda(),reduction="none").mean(1)
                        fl=F.binary_cross_entropy_with_logits(z["failure"][:,0],torch.from_numpy(failure[idx]).cuda())
                        fp=F.binary_cross_entropy_with_logits(z["failure"][:,1],torch.from_numpy(future[idx]).cuda(),reduction="none")
                        geometry=F.smooth_l1_loss(torch.cdist(F.normalize(z["embedding"].float()),F.normalize(z["embedding"].float())),
                                                  2*(1-torch.exp(-torch.cdist(joints,joints))))
                        teacher_logits=torch.as_tensor(np.stack([teacher_map[k] for k in idx]),device="cuda")
                        kd=F.kl_div(F.log_softmax(z["action"].float()/2,1),
                                    (teacher_logits/2).softmax(1),reduction="batchmean")*4
                        losses=torch.stack([F.cross_entropy(z["action"],y),pl,
                                            (dl*active).sum()/active.sum().clamp_min(1),fl,
                                            (fp*active).sum()/active.sum().clamp_min(1),geometry,kd])
                        weight=losses.new_tensor([1.,.8,1.,.25,.25,.1,.35 if "kd" in mode else 0.])
                        if mode.startswith("gated"):
                            v=model.log_weights.clamp(-3,3)
                            loss=((losses*(-v).exp()+v)*weight).sum()
                        else:
                            loss=(losses*weight).sum()
                    if step==0:
                        vec=[torch.autograd.grad(t,z["visual"],retain_graph=True)[0].float().flatten() for t in losses]
                        matrix=torch.stack(vec)
                        norm=matrix.norm(dim=1)
                        cosine=F.normalize(matrix)@F.normalize(matrix).T
                        for k,name in enumerate(loss_names):
                            gradients.append(dict(mode=mode,seed=seed,epoch=epoch+1,task=name,norm=float(norm[k]),
                                                  cosine_action=float(cosine[k,0]),cosine_delta=float(cosine[k,2])))
                    amp.scale(loss).backward()
                    amp.step(opt)
                    amp.update()
                tmp=resume.with_suffix(".tmp")
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=amp.state_dict(),epoch=epoch+1),tmp)
                tmp.replace(resume)
            tmp=path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict()),tmp)
            tmp.replace(path)
            model.eval()
            for symptom in ("measured","camera","partial","sensor_noise","occlusion","low_resolution","no_mask"):
                all_out={}
                tick=perf_counter()
                with torch.inference_mode(),torch.autocast("cuda",torch.float16):
                    for idx in np.array_split(val,int(np.ceil(len(val)/96))):
                        im,m,b,d,joints=batch(idx)
                        available=torch.ones_like(joints,dtype=torch.bool) if symptom in ("measured","partial","sensor_noise") else torch.zeros_like(joints,dtype=torch.bool)
                        if symptom=="partial":
                            available[:,::2]=False
                        if symptom=="sensor_noise":
                            joints=joints+.12*torch.randn_like(joints)
                        if symptom=="occlusion":
                            im[:,:,54:106,54:106]=114
                            m[:,:,27:53,27:53]=0
                        if symptom=="low_resolution":
                            im=F.interpolate(F.interpolate(im.float(),size=(40,40),mode="area"),size=(160,160),mode="bilinear",align_corners=False)
                        if symptom=="no_mask":
                            m.zero_()
                        z=model(im,m,b,d,joints,available)
                        for k,t in z.items():
                            if k!="visual":
                                all_out.setdefault(k,[]).append(t.float().cpu().numpy())
                pred={k:np.concatenate(t) for k,t in all_out.items()}
                score=torch.from_numpy(pred["action"]).softmax(1).numpy()
                predicted_pose=qfit.inverse_transform(pred["pose"])
                change=dfit.inverse_transform(pred["delta"])
                matched=valid_pair[val]
                actual=dfit.inverse_transform(dz[val][matched])
                error=np.abs(change[matched]-actual)
                row=dict(mode=mode,seed=seed,sensor=symptom,rows=len(val),
                         macro_f1=f1_score(labels[val],score.argmax(1),average="macro"),
                         failure_ap=average_precision_score(labels[val]==minority,score[:,minority]),
                         future_ap=average_precision_score(future[val][matched],pred["failure"][matched,1]),
                         pose_mae=np.abs(predicted_pose-q[val]).mean(),
                         j6_mae=np.abs(predicted_pose[:,5]-q[val,5]).mean(),
                         delta_rmse=np.sqrt(np.square(error).mean()),
                         cached_ms_frame=1000*(perf_counter()-tick)/len(val),
                         cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                         seconds=perf_counter()-started)
                rows.append(row)
                if symptom in ("camera","measured"):
                    np.savez_compressed(output/f"{mode}_{seed}_{symptom}.npz",frame_id=ids[val],**pred)
            print(mode,seed,flush=True)
            save(rows,output,"shared")
            if gradients:
                save(gradients,output,"gradients")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("results","weights","output"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
