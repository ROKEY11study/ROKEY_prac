"""Project measured joints and verified caption embeddings with Train-only PCA."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from aihub_suction_caption import CaptionRGB


def project_joints(root):
    fields = ["sample_id", "group_id", "research_split", "joint_values", "behavior"]
    rows = pd.read_parquet(root / "manifest_rgbd_verified.parquet", columns=fields, filters=[("modality", "=", "robot")])
    valid = rows.research_split.isin(["train", "val", "test"]) & rows.joint_values.notna() & rows.joint_values.ne("null")
    rows = rows.loc[valid].reset_index(drop=True)
    values = pd.DataFrame(rows.joint_values.map(json.loads).tolist()).reindex(columns=[f"j{i}" for i in range(1, 7)])
    values = values.astype(float).to_numpy()
    fit = rows.research_split.eq("train") & np.isfinite(values).all(1)
    standardizer = StandardScaler().fit(values[fit])
    pca = PCA(2).fit(standardizer.transform(values[fit]))
    picked = rows.loc[np.isfinite(values).all(1)].groupby("research_split").sample(n=450, random_state=42)
    coords = pca.transform(standardizer.transform(values[picked.index]))
    picked.drop(columns="joint_values").assign(pc1=coords[:, 0], pc2=coords[:, 1]).to_parquet(
        root / "full_eda/joint_projection.parquet", index=False)
    pd.DataFrame(dict(component=[1, 2], variance=pca.explained_variance_ratio_, train=int(fit.sum()))).to_csv(
        root / "full_eda/joint_projection_variance.csv", index=False)


@torch.inference_mode()
def project_captions(data, root, weights):
    source = root / "caption_verified"
    cohorts = pd.read_parquet(source / "retrieval_cohorts.parquet")
    manifest = pd.read_parquet(root / "manifest_rgbd_verified.parquet", filters=[("modality", "=", "caption")])
    visual = resnet18()
    visual.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    visual.fc = nn.Identity()
    visual.cuda().eval()
    saved = torch.load(source / "caption_alignment.pt", map_location="cpu", weights_only=True)
    image_head = nn.Sequential(nn.Linear(512,256), nn.GELU(), nn.Linear(256,64)).cuda().eval()
    text_head = nn.Sequential(nn.Linear(128,192), nn.GELU(), nn.Linear(192,64)).cuda().eval()
    image_head.load_state_dict(saved["image"])
    text_head.load_state_dict(saved["text"])
    vocab, reduce = joblib.load(source / "caption_text.joblib")
    mean = torch.tensor([.485,.456,.406], device="cuda")[None,:,None,None]
    std = torch.tensor([.229,.224,.225], device="cuda")[None,:,None,None]
    values = []
    for role, count in (("train",240), ("val",140), ("holdout",140)):
        picked = cohorts.loc[cohorts.research_split.eq(role)].sample(n=count, random_state=11)
        frame = picked[["sample_id"]].merge(manifest, on="sample_id", validate="one_to_one")
        dataset = CaptionRGB(data, frame, role, size=224)
        loader = DataLoader(dataset, batch_size=32, num_workers=3)
        with torch.autocast("cuda", dtype=torch.float16):
            encoded = [visual((batch["rgb"].cuda().permute(0,3,1,2).float()/255-mean)/std).float() for batch in loader]
        language = reduce.transform(vocab.transform(frame.caption)).astype(np.float32)
        image = F.normalize(image_head(torch.cat(encoded))).cpu().numpy()
        text = F.normalize(text_head(torch.as_tensor(language, device="cuda"))).cpu().numpy()
        values.append((role, frame[["sample_id", "group_id"]], image, text))
    reference = np.r_[values[0][2], values[0][3]]
    pca = PCA(2).fit(reference)
    rows = []
    for role, frame, image, text in values:
        for modality, embedding in (("image", image), ("caption", text)):
            coords = pca.transform(embedding)
            rows.append(frame.assign(role=role, modality=modality, pc1=coords[:, 0], pc2=coords[:, 1]))
    pd.concat(rows, ignore_index=True).to_parquet(root / "full_eda/caption_projection.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "root", "weights"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    (args.root / "full_eda").mkdir(exist_ok=True)
    project_joints(args.root)
    project_captions(args.data, args.root, args.weights)
