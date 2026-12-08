"""Matched paper-inspired domain generalization on a locked CR holdout."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from aihub_cnn_finetune import Transfer, spatial
from aihub_geometry_followup import group_keys
from aihub_phase4_augmentation import perturb
from aihub_state_pairs import JOINTS


def run(source, followup, weights, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(source/"full_data/frames.parquet")
    cr = group_keys(frame)["CR_code"]
    held = pd.read_csv(followup/"geometry/holdout_groups.csv", dtype={"value":str})
    exclude = cr.isin(held.loc[held.type.eq("CR_code"),"value"]).to_numpy()
    train = np.flatnonzero(frame.role.eq("train").to_numpy() & ~exclude)
    in_domain = np.flatnonzero(frame.role.eq("val").to_numpy() & ~exclude)
    external = np.flatnonzero(frame.role.eq("val").to_numpy() & exclude)
    pix = followup/"cnn_full/pixels"
    images = np.load(pix/"pixels.npy",mmap_mode="r")
    if not np.array_equal(np.load(pix/"ids.npy"),frame.frame_id.to_numpy(str)):
        raise ValueError("Cache ordering mismatch")
    bits, boxes, found = spatial(source/"full_embedding",frame)
    joint = frame[JOINTS].to_numpy(np.float32)
    joint = StandardScaler().fit(joint[train]).transform(joint)
    labels = pd.Categorical(frame.behavior).codes.astype(np.int64)
    groups = pd.Categorical(cr.fillna("unknown")).codes.astype(np.int64)

    def batch(idx):
        return (torch.from_numpy(images[idx].copy()).cuda().permute(0,3,1,2).float(),
                torch.from_numpy(np.unpackbits(bits[idx],axis=1).reshape(-1,1,80,80)).cuda(),
                torch.from_numpy(boxes[idx]).cuda(),torch.from_numpy(found[idx]).cuda(),
                torch.from_numpy(joint[idx]).cuda(),torch.from_numpy(labels[idx]).cuda())

    rows=[]
    modes=("erm","augmentation","mix_random_l1","mix_cross_l1","mix_random_l2","mix_augmentation",
           "group_dro","coral")
    for seed in (42,43):
        rng=np.random.default_rng(seed)
        fit=rng.choice(train,12288,replace=False)
        control=rng.choice(in_domain,2400,replace=False)
        for mode in modes:
            start=monotonic()
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng=np.random.default_rng(seed)
            torch.cuda.reset_peak_memory_stats()
            net=Transfer("resnet18","partial","joints_rgb_mask","action",len(np.unique(labels)),weights).cuda()
            optimizer=torch.optim.AdamW(filter(lambda p:p.requires_grad,net.parameters()),lr=3e-4,weight_decay=.01)
            amp=torch.amp.GradScaler("cuda")
            log_weight=torch.zeros(int(groups.max())+1,device="cuda")
            hooked={}
            batch_groups=None

            def style(_, args, x):
                if not net.training or rng.random()>=.5:
                    return x
                n=len(batch_groups)
                if mode=="mix_cross_l1":
                    candidates = batch_groups[:,None]!=batch_groups[None,:]
                    donor=(torch.rand_like(candidates,dtype=torch.float32)+2*candidates).argmax(1)
                else:
                    donor=torch.randperm(n,device=x.device)
                donor=torch.cat([donor,donor+n])
                mu=x.mean(dim=(2,3),keepdim=True).detach()
                sigma=(x.float().var(dim=(2,3),keepdim=True,unbiased=False)+1e-6).sqrt().detach().to(x.dtype)
                lam=x.new_tensor(rng.beta(.1,.1,n)).repeat(2).view(-1,1,1,1)
                return (x-mu)/sigma*(lam*sigma+(1-lam)*sigma[donor])+lam*mu+(1-lam)*mu[donor]

            def capture(_,args):
                hooked["features"]=args[0]

            handles=[]
            if mode.startswith("mix"):
                handles.append((net.net.layer2 if mode=="mix_random_l2" else net.net.layer1).register_forward_hook(style))
            if mode=="coral":
                handles.append(net.head.register_forward_pre_hook(capture))
            path=output/f"{mode}_{seed}.pt"
            if path.exists():
                state=torch.load(path,weights_only=True)
                net.load_state_dict(state["model"])
            else:
                for epoch in range(3):
                    net.train()
                    for step,idx in enumerate(np.array_split(rng.permutation(fit),192)):
                        rgb,mask,box,detected,joint_data,y=batch(idx)
                        batch_groups=torch.as_tensor(groups[idx],device="cuda")
                        if mode in ("augmentation","mix_augmentation"):
                            rgb,mask=perturb(("color","background","resolution","erasing")[step%4],rgb,mask)
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast("cuda",torch.float16):
                            logits=net(rgb,mask,box,detected,joint_data)
                            errors=F.cross_entropy(logits,y,reduction="none")
                        loss=errors.mean()
                        if mode=="group_dro":
                            support=torch.bincount(batch_groups,minlength=len(log_weight))
                            present=support>0
                            group_loss=torch.zeros_like(log_weight).scatter_add(0,batch_groups,errors)/support.clamp_min(1)
                            log_weight += .025*group_loss.detach()
                            loss=(log_weight[present].softmax(0)*group_loss[present]).sum()
                        if mode=="coral":
                            vals, counts=np.unique(groups[idx],return_counts=True)
                            largest=vals[np.argsort(counts)[-2:]]
                            if len(largest)==2 and counts[np.argsort(counts)[-2]]>1:
                                a,b=[hooked["features"][batch_groups==i].float() for i in largest]
                                loss=loss+.1*((a.mean(0)-b.mean(0)).square().mean()+
                                               (torch.cov(a.T)-torch.cov(b.T)).square().mean())
                        amp.scale(loss).backward()
                        amp.step(optimizer)
                        amp.update()
                state=dict(model=net.state_dict(),optimizer=optimizer.state_dict(),scaler=amp.state_dict(),
                           seconds=monotonic()-start, peak_vram_mib=torch.cuda.max_memory_allocated()/2**20)
                tmp=path.with_suffix(".tmp")
                torch.save(state,tmp)
                tmp.replace(path)
            for handle in handles:
                handle.remove()
            net.eval()
            with torch.inference_mode(),torch.autocast("cuda",torch.float16):
                for role,idx in (("in_domain_validation",control),("CR_holdout_final",external)):
                    for probe in ("clean","occlusion","resolution","background"):
                        pred=[]
                        for part in np.array_split(idx,24):
                            rgb,mask,box,detected,q,_=batch(part)
                            rgb,mask=perturb(probe,rgb,mask)
                            pred.extend(net(rgb,mask,box,detected,q).argmax(1).tolist())
                        pred=np.asarray(pred)
                        scores=[f1_score(labels[idx][g],pred[g],average="macro",zero_division=0)
                                for v in np.unique(groups[idx]) for g in [groups[idx]==v] if g.sum()>=20]
                        rows.append(dict(mode=mode,seed=seed,role=role,probe=probe,rows=len(idx),
                                         macro_f1=f1_score(labels[idx],pred,average="macro",zero_division=0),
                                         worst_group=min(scores,default=np.nan),seconds=state["seconds"],
                                         peak_vram_mib=state["peak_vram_mib"]))
            print(mode,seed,flush=True)
            pd.DataFrame(rows).to_csv(output/"results.csv",index=False)
    pd.DataFrame(rows).to_parquet(output/"results.parquet",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("source","followup","weights","output"):
        p.add_argument(field,type=Path)
    run(**vars(p.parse_args()))
