"""Stage a bounded, class-agnostic or multiclass product YOLO pilot."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from PIL import Image

from aihub_suction_data import ProductRGBDataset


def polygons(value):
    for polygon in value or ():
        pp=np.asarray(polygon,dtype=float)
        if pp.ndim==2 and pp.shape[1]%2==0:
            for part in pp:
                yield part.reshape(-1,2)
        elif pp.ndim==1 and len(pp)%2==0:
            yield pp.reshape(-1,2)


def valid_polygon(points,width,height):
    if len(points)<3 or not np.isfinite(points).all():
        return None
    normalized=points / [width,height]
    if ((normalized<-.01)|(normalized>1.01)).any():
        return None
    normalized=normalized.clip(0,1)
    x,y=normalized.T
    area=abs(x@np.roll(y,1)-y@np.roll(x,1))/2
    return normalized if area>1e-7 else None


def object_labels(objects, width, height, mapping, task, multiclass):
    for obj in json.loads(objects):
        cls = mapping.get(obj["class_name"] if multiclass else "product")
        if cls is None:
            continue
        parts = [part for poly in polygons(obj.get("segmentation_points"))
                 if (part := valid_polygon(poly, width, height)) is not None]
        if not parts:
            continue
        if task == "detect":
            points = np.concatenate(parts)
            lo, hi = points.min(0), points.max(0)
            yield [cls, *((hi + lo) / 2), *(hi - lo)], len(parts)
        else:
            # YOLO represents each instance with one exterior ring.
            largest = max(parts, key=lambda a: abs(a[:, 0] @ np.roll(a[:, 1], 1)
                                                    - a[:, 1] @ np.roll(a[:, 0], 1)))
            yield [cls, *largest.ravel()], len(parts)


def prepare(root,manifest,output,train_size,val_size,task,multiclass,seed=42):
    if min(train_size,val_size)<1 or train_size+val_size>6000:
        raise ValueError("Pilot requires positive sample sizes bounded by 6000 total")
    if shutil.disk_usage(output.parent).free<50*2**30:
        raise RuntimeError("Pilot requires 50 GiB spare disk")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty staging directory: {output}")
    frame=pd.read_parquet(manifest)
    selected={}
    limit={"train":train_size,"val":val_size}
    for split,n in limit.items():
        src=frame.loc[frame.modality.eq("product") & frame.research_split.eq(split)]
        # Cap each work group at one image before sampling.
        selected[split]=src.sample(frac=1,random_state=seed).drop_duplicates("group_id").head(n)
    for split, sample in selected.items():
        if len(sample) != limit[split]:
            raise ValueError(f"Insufficient distinct {split} groups for {limit[split]} samples")
    if set(selected["train"].group_id)&set(selected["val"].group_id):
        raise ValueError("Pilot groups overlap")
    category=sorted(selected["train"].product_class.dropna().unique()) if multiclass else ["product"]
    mapping=dict(zip(category,range(len(category))))
    rows=[]
    for split,chunk in selected.items():
        ds=ProductRGBDataset(root,chunk,split)
        images=output/"images"/split
        labels=output/"labels"/split
        images.mkdir(parents=True,exist_ok=True)
        labels.mkdir(parents=True,exist_ok=True)
        for i,row in enumerate(ds.rows.itertuples(index=False)):
            sample=ds[i]
            img=sample["rgb"]
            h,w=img.shape[:2]
            entries=[]
            for entry, parts in object_labels(row.objects, w, h, mapping, task, multiclass):
                entries.append(entry)
                rows.append(dict(sample_id=row.sample_id,split=split,staged_name=f"{i:06}.jpg",
                                 multipart_parts=parts,group_id=row.group_id))
            if not entries:
                continue
            image=Image.fromarray(img)
            image.thumbnail((640,640),Image.Resampling.BILINEAR)
            image.save(images/f"{i:06}.jpg",quality=95)
            (labels/f"{i:06}.txt").write_text("\n".join(
                f"{a[0]} "+" ".join(f"{x:.7f}" for x in a[1:]) for a in entries)+"\n")
        ds.store.close()
    output.mkdir(parents=True,exist_ok=True)
    (output/"dataset.yaml").write_text(json.dumps(dict(path=str(output.resolve()),train="images/train",
                                                       val="images/val",names=category),ensure_ascii=False))
    pd.DataFrame(rows).to_parquet(output/"staged_instances.parquet",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","manifest","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--train-size",type=int,default=1500)
    p.add_argument("--val-size",type=int,default=400)
    p.add_argument("--task",choices=("detect","segment"),default="segment")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--multiclass",action="store_true")
    prepare(**vars(p.parse_args()))
