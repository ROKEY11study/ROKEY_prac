"""Read AI Hub RGB, depth and annotation directly from bounded worker-local ZIP handles."""
from collections import OrderedDict
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class ZipMembers:
    def __init__(self,root,capacity=12):
        if capacity<1:
            raise ValueError("capacity must be positive")
        self.root=Path(root)
        self.capacity=capacity
        self.pid=None
        self.handles=OrderedDict()

    def close(self):
        for archive,_ in self.handles.values():
            archive.close()
        self.handles.clear()

    def __getstate__(self):
        return dict(root=self.root,capacity=self.capacity,pid=None,handles=OrderedDict())

    def read(self,path,index,member):
        if os.getpid()!=self.pid:
            self.close()
            self.pid=os.getpid()
        if path not in self.handles:
            archive=ZipFile(self.root/path,metadata_encoding="cp866")
            self.handles[path]=(archive,archive.infolist())
            if len(self.handles)>self.capacity:
                _,(expired,_)=self.handles.popitem(last=False)
                expired.close()
        self.handles.move_to_end(path)
        archive,entries=self.handles[path]
        entry=entries[int(index)]
        if entry.filename!=member:
            raise ValueError(f"ZIP index differs from manifest: {path}")
        return archive.read(entry)


class ZipDataset(Dataset):
    modality=None
    fields=("rgb",)

    def __init__(self,root,manifest,split,*,size=None,capacity=12):
        frame=pd.read_parquet(manifest) if isinstance(manifest,(str,Path)) else manifest
        self.rows=frame.loc[(frame.modality==self.modality)&(frame.research_split==split)].reset_index(drop=True)
        self.store=ZipMembers(root,capacity)
        self.size=size

    def __len__(self):
        return len(self.rows)

    def member(self,row,key):
        return self.store.read(row[f"{key}_archive_path"],row[f"{key}_member_id"],row[f"{key}_archive_member"])

    def __getitem__(self,index):
        row=self.rows.iloc[index]
        out={"sample_id":row.sample_id,"group_id":row.group_id}
        for key in self.fields:
            if key=="label":
                out[key]=json.loads(self.member(row,key))
                continue
            with Image.open(io.BytesIO(self.member(row,key))) as raw:
                image=raw.convert("RGB") if key=="rgb" else raw
                if self.size:
                    method=Image.Resampling.BILINEAR if key=="rgb" else Image.Resampling.NEAREST
                    image=image.resize((self.size,self.size),method)
                arr=np.array(image)
                if key=="depth":
                    if arr.ndim!=2 or arr.dtype.kind not in "ui" or arr.min()<0 or arr.max()>65535:
                        raise ValueError(f"Unexpected depth representation: {row.sample_id}")
                    arr=arr.astype(np.uint16,copy=False)
                out[key]=arr
        return out


class RobotImageDataset(ZipDataset):
    modality="robot"
    fields=("rgb","label")


class ProductRGBDataset(ZipDataset):
    modality="product"


class ProductRGBDDataset(ProductRGBDataset):
    fields=("rgb","depth")


class GraspPoseDataset(ProductRGBDDataset):
    fields=("rgb","depth","label")


class GraspSuccessDataset(ProductRGBDDataset):
    def __getitem__(self,index):
        sample=super().__getitem__(index)
        sample["grasp_success"]=int(self.rows.grasp_success.iat[index])
        return sample


class CaptionDataset(ZipDataset):
    modality="caption"
    fields=("rgb","label")


class PairedRobotProductDataset(Dataset):
    def __init__(self,root,manifest,split,**options):
        self.robot=RobotImageDataset(root,manifest,split,**options)
        self.product=ProductRGBDDataset(root,manifest,split,**options)
        unique=self.product.rows.reset_index().drop_duplicates("group_id",keep=False).set_index("group_id")["index"]
        match=self.robot.rows.group_id.map(unique).dropna()
        self.index=tuple(zip(match.index,match.astype(int)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self,index):
        robot,product=self.index[index]
        return {"robot":self.robot[robot],"product":self.product[product],"time_alignment":"unverified"}
