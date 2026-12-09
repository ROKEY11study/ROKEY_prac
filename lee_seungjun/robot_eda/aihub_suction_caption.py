"""Pilot Korean image–caption alignment on verified links and grouped splits."""
import argparse
import re
import unicodedata
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from aihub_suction_data import CaptionDataset


class CaptionRGB(CaptionDataset):
    fields=("rgb",)


def normalized_text(sentence):
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", sentence).casefold()).strip()


def run(data,out,weights,verified=False):
    inputs = out
    if verified:
        out = inputs / "caption_verified"
        out.mkdir(exist_ok=True)
    manifest = "manifest_rgbd_verified.parquet" if verified else "manifest_linked.parquet"
    f=pd.read_parquet(inputs / manifest)
    base=f.loc[f.modality.ne("caption")].drop_duplicates("sample_name",keep=False).set_index("sample_name")
    captions=f.loc[f.modality.eq("caption") & f.caption_link.isin(["sha256","pixels"])].copy()
    if verified:
        links = pd.read_parquet(inputs / "caption_links.parquet", columns=["sample_id", "linked_sample_ids"])
        links = links.explode("linked_sample_ids").dropna()
        linked = f.set_index("sample_id")[["behavior", "product_class"]]
        links = links.join(linked, on="linked_sample_ids")
        for original, probe in (("behavior", "action"), ("product_class", "product")):
            labels = links.dropna(subset=[original]).groupby("sample_id")[original].agg(["nunique", "first"])
            captions[probe] = captions.sample_id.map(labels.loc[labels["nunique"].eq(1), "first"])
    else:
        captions["action"]=captions.sample_name.map(base.behavior)
        captions["product"]=captions.sample_name.map(base.product_class)
    captions = captions.dropna(subset=["caption"]).copy()
    captions["normalized"] = captions.caption.map(normalized_text)
    seen = set(captions.loc[captions.research_split.eq("train"), "normalized"])
    sets={}
    budgets = [("train",1800),("val",450)]
    if verified:
        budgets += [("holdout",450)]
    for role,limit in budgets:
        frame=captions.loc[captions.research_split.eq(role)]
        key = "normalized" if verified else "caption"
        sets[role]=frame.sample(frac=1,random_state=42).drop_duplicates("group_id").drop_duplicates(key).head(limit)
    group_sets = [set(frame.group_id) for frame in sets.values()]
    if sum(map(len, group_sets)) != len(set.union(*group_sets)):
        raise ValueError("Caption work groups overlap")
    if verified:
        pd.concat(sets.values())[["sample_id","group_id","research_split","normalized"]].to_parquet(
            out / "retrieval_cohorts.parquet", index=False)
    start=perf_counter()
    visual=resnet18()
    checkpoint=next(weights.glob("resnet18*.pth"))
    visual.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
    visual.fc=nn.Identity()
    visual.cuda().eval()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    vocab=TfidfVectorizer(analyzer="char",ngram_range=(2,4),min_df=2,max_features=6000)
    train_text=vocab.fit_transform(sets["train"].caption)
    reduce=TruncatedSVD(n_components=128,random_state=42).fit(train_text)
    joblib.dump((vocab,reduce),out/"caption_text.joblib")
    embeds={}
    for role,frame in sets.items():
        dataset=CaptionRGB(data,frame,role,size=224)
        dl=DataLoader(dataset,batch_size=64,num_workers=4,persistent_workers=True)
        chunks=[]
        with torch.inference_mode(),torch.autocast("cuda",torch.float16):
            for batch in dl:
                images=batch["rgb"].cuda().permute(0,3,1,2).float()/255
                chunks.append(visual((images-mean)/std).float())
        language=reduce.transform(vocab.transform(frame.caption)).astype(np.float32)
        embeds[role]=(torch.cat(chunks),torch.from_numpy(language).cuda())
    torch.manual_seed(42)
    image_head=nn.Sequential(nn.Linear(512,256),nn.GELU(),nn.Linear(256,64)).cuda()
    text_head=nn.Sequential(nn.Linear(128,192),nn.GELU(),nn.Linear(192,64)).cuda()
    opt=torch.optim.AdamW([*image_head.parameters(),*text_head.parameters()],lr=.002)
    train,language=embeds["train"]
    for epoch in range(24):
        for idx in torch.randperm(len(train),device="cuda").split(128):
            opt.zero_grad(set_to_none=True)
            scores=F.normalize(image_head(train[idx]))@F.normalize(text_head(language[idx])).T/.1
            labels=torch.arange(len(idx),device="cuda")
            loss=(F.cross_entropy(scores,labels)+F.cross_entropy(scores.T,labels))/2
            loss.backward()
            opt.step()
    path=out/"caption_alignment.pt"
    torch.save(dict(image=image_head.state_dict(),text=text_head.state_dict(),
                    optimizer=opt.state_dict(),epoch=24),path)
    with torch.inference_mode():
        projected={role:image_head(x).cpu().numpy() for role,(x,_) in embeds.items()}
        records=[]
        for role in (name for name in sets if name != "train"):
            img, text = embeds[role]
            sim=F.normalize(image_head(img))@F.normalize(text_head(text)).T
            all_queries = torch.ones(len(sim), dtype=torch.bool, device="cuda")
            query_sets = [("all", all_queries)]
            if verified:
                novel = torch.tensor(~sets[role].normalized.isin(seen).to_numpy(), device="cuda")
                if novel.any():
                    query_sets.append(("novel_text", novel))
            for name,matrix in (("image_to_text",sim),("text_to_image",sim.T)):
                rank=matrix.topk(10).indices
                correct=rank.eq(torch.arange(len(sim),device="cuda")[:,None])
                for cohort, valid in query_sets:
                    for k in (1,5,10):
                        records.append(dict(task=name,mode="char_tf_idf_contrastive",k=k,train=len(train),
                                            val=len(sim),role=role,cohort=cohort,queries=int(valid.sum()),
                                            recall=float(correct[valid,:k].any(1).float().mean())))
    for name in ("action","product"):
        y=sets["train"][name].to_numpy()
        z=sets["val"][name].to_numpy()
        fit=pd.notna(y)
        val=pd.notna(z)&np.isin(z,y[fit])
        if len(np.unique(y[fit]))<2 or not val.any():
            continue
        for method,a,b in (("rgb",train.cpu().numpy(),embeds["val"][0].cpu().numpy()),
                           ("aligned_image_only",projected["train"],projected["val"])):
            reg=LogisticRegression(max_iter=250).fit(a[fit],y[fit])
            records.append(dict(task=f"{name}_linear_probe",mode=method,train=int(fit.sum()),
                                val=int(val.sum()),macro_f1=f1_score(z[val],reg.predict(b[val]),average="macro")))
    result=pd.DataFrame(records).assign(elapsed_seconds=perf_counter()-start)
    result.to_csv(out/"caption_pilot.csv",index=False)
    result.to_parquet(out/"caption_pilot.parquet",index=False)
    print(result.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("data","out","weights"):
        p.add_argument(field,type=Path)
    p.add_argument("--verified", action="store_true")
    run(**vars(p.parse_args()))
