"""Inventory AI Hub ZIP members and assign conservative work-group splits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import unicodedata

import pandas as pd

import _runtime_compat  # Add sibling packages for historical script invocations.
from data.zip_members import open_archive

NAME = re.compile(r"^(?P<prefix>.+?_(?P<cr>CR\d+)_.+_\d+)_(?P<view>\d+)_(?P<date>20\d{6})(?:_img_\d+)?$")


def logical(member):
    name = PurePosixPath(member).stem
    for codec in ("cp866", "cp437"):
        if NAME.fullmatch(re.sub(r"_(depth|caption)$", "", name)) and any("\uac00" <= c <= "\ud7a3" for c in name):
            break
        try:
            name = name.encode(codec).decode("utf-8")
            break
        except UnicodeError:
            continue
    return re.sub(r"_(depth|caption)$", "", unicodedata.normalize("NFC", name))


def group(name):
    match = NAME.fullmatch(name)
    return f"{match['prefix']}_{match['date']}" if match else None


def inventory(root, path):
    mod = "caption" if path.stem == "SbL" else ("robot" if "Robot_arm" in path.name else "product")
    role = {"T": "train", "V": "val"}.get(path.name[0], "unspecified")
    with open_archive(path) as archive:
        return [dict(modality=mod, original_split=role, archive_path=str(path.relative_to(root)),
                     archive_member=entry.filename, member_id=i, kind=PurePosixPath(entry.filename).suffix.lower(),
                     sample_name=logical(entry.filename), crc32=entry.CRC, bytes=entry.file_size,
                     offset=entry.header_offset)
                for i,entry in enumerate(archive.infolist()) if not entry.is_dir()]


def metadata(mod, data):
    info = data.get("camera_info") or {}
    intr = info.get("camera_intrinsic_param")
    fields = dict(camera_id=info.get("camera_name"), intrinsics=json.dumps(intr,ensure_ascii=False) if intr else None)
    if mod == "caption":
        return dict(caption=data.get("image_caption"), image_id=(data.get("image") or {}).get("file_name"))
    if mod == "robot":
        key = data.get("data_key") or {}
        return dict(**fields, image_id=data.get("image_file_name"),video_id=key.get("video"),
                    timestamp=key.get("time"),product_class=data.get("object_name"),
                    joint_values=json.dumps(data.get("robot_joint_value")),
                    behavior=data.get("robot_behaviors"),robot_speed=data.get("robot_speed"),
                    robot_trajectory=data.get("robot_trajectory"),robot_tf=json.dumps(data.get("robot_tf")),
                    chessboard_tf=json.dumps(data.get("chessboard_tf")))
    objects = data.get("objects") or []
    grip = data.get("grip_data")
    return dict(**fields,image_id=data.get("2D_image_file_name"),grasp_pose=json.dumps(grip),
                grasp_success=data.get("grip_succeed"),objects=json.dumps(objects,ensure_ascii=False),
                object_count=len(objects),product_class=objects[0].get("class_name") if objects else None,
                box_type=data.get("box_type"),grasp_regions=json.dumps(data.get("human_annotation_grasp")),
                robot_tf=json.dumps(data.get("robot_tf")))


def parse_archive(root, path, rows):
    records = []
    with open_archive(root/path) as archive:
        entries=archive.infolist()
        for row in rows:
            try:
                value=metadata(row.modality,json.loads(archive.read(entries[row.member_id])))
                value.update(parse_ok=True,parse_error=None)
            except (ValueError, KeyError, TypeError, OSError) as error:
                value=dict(parse_ok=False,parse_error=f"{type(error).__name__}: {error}")
            records.append(dict(modality=row.modality,original_split=row.original_split,
                                sample_name=row.sample_name,**value))
    return records


def run(root, frozen, output, workers):
    if shutil.disk_usage(output.parent).free < 50 * 2**30:
        raise RuntimeError("Less than 50 GiB free")
    output.mkdir(parents=True,exist_ok=True)
    archives=sorted(root.rglob("*.zip"))
    with ThreadPoolExecutor(workers) as pool:
        catalog=pd.DataFrame(row for batch in pool.map(lambda p:inventory(root,p),archives) for row in batch)
    catalog.to_parquet(output/"archive_members.parquet",index=False)
    print(len(archives),catalog.kind.value_counts().to_dict(),flush=True)
    index=["modality","original_split","sample_name"]
    labels=catalog.loc[catalog.kind.eq(".json")].drop_duplicates(index,keep=False)
    chunks=list(labels.groupby("archive_path",sort=False))
    with ThreadPoolExecutor(workers) as pool:
        meta=pd.DataFrame(row for batch in pool.map(
            lambda item:parse_archive(root,item[0],item[1].itertuples(index=False)),chunks) for row in batch)
    print("JSON parsed",int(meta.parse_ok.sum()),flush=True)
    key=catalog.groupby(index,sort=False).size().rename("members").reset_index()
    samples=key.merge(meta,on=index,how="left",validate="one_to_one")
    for kind,prefix in ((".jpg","rgb"),(".png","depth"),(".json","label")):
        select=catalog.loc[catalog.kind.eq(kind)]
        metadata_keys=["archive_path","archive_member","member_id","crc32","bytes"]
        sample_rows=select.drop_duplicates(index,keep=False)[index+metadata_keys]
        samples=samples.merge(sample_rows.rename(columns={k:f"{prefix}_{k}" for k in metadata_keys}),
                              on=index,how="left",validate="one_to_one")
    samples["group_id"]=samples.sample_name.map(group)
    samples["sample_id"]=samples[index].agg("/".join,axis=1)
    name_parts=samples.sample_name.str.extract(NAME)
    samples["CR_code"]=name_parts.cr
    samples["collection_date"]=name_parts.date
    frozen_frames=pd.read_parquet(frozen,columns=["logical_image_name","video_id","role"])
    frozen_frames["sample_name"]=frozen_frames.logical_image_name.map(logical)
    frozen_frames["group_id"]=frozen_frames.video_id.map(logical).map(group)
    frozen_name=frozen_frames.drop_duplicates("sample_name",keep=False).set_index("sample_name").role
    role_sets=frozen_frames.dropna(subset=["group_id"]).groupby("group_id").role.agg(frozenset)
    samples["frozen_robot_split"]=samples.sample_name.map(frozen_name).where(samples.modality.eq("robot"))
    presence=(samples[["modality","original_split","group_id"]].dropna().drop_duplicates()
              .groupby("group_id")[["modality","original_split"]].apply(lambda g:set(zip(g.modality,g.original_split))))
    cross={f"{m}_{s}_vs_{n}_{t}":sum({(m,s),(n,t)}<=p for p in presence)
           for m,s,n,t in [("robot","train","product","val"),("robot","val","product","train"),
                           ("product","train","product","val")]}
    complete=samples.rgb_archive_path.notna() & samples.label_archive_path.notna()
    complete &= ~samples.modality.eq("product") | samples.depth_archive_path.notna()
    samples["matching_status"]=complete.map({True:"complete",False:"missing_or_duplicate_member"})
    held_groups=set(role_sets.index[role_sets.map(lambda s:bool(s & {"val","test"}))])
    exact_keys=["rgb_crc32","rgb_bytes"]
    samples["research_split"]="quarantine"
    samples["exclusion_reason"]="unverified_group"
    assignments=[]
    for i,row in enumerate(samples.itertuples(index=False)):
        roles=role_sets.get(row.group_id,frozenset())
        role,reason="quarantine","unverified_group"
        if not complete.iat[i] or row.parse_ok is not True:
            reason="invalid_or_missing_member"
        elif row.modality=="robot" and isinstance(row.frozen_robot_split,str):
            role,reason=row.frozen_robot_split,""
        elif row.modality=="robot":
            reason="outside_frozen_robot_subset"
        elif len(roles)>1:
            reason="conflicting_frozen_roles"
        elif row.modality=="caption":
            reason="pending_caption_image_verification"
        elif len(roles)==1:
            role,reason=next(iter(roles)),""
        elif row.group_id and row.original_split=="val":
            role,reason="holdout",""
        elif row.group_id and row.original_split=="train":
            role,reason="train",""
        assignments.append((role,reason))
    samples["research_split"],samples["exclusion_reason"]=zip(*assignments)
    # CRC and size only nominate candidates. Quarantine possible held duplicates conservatively.
    held=samples.research_split.isin(["val","test","holdout"]) | samples.group_id.isin(held_groups)
    potential=pd.MultiIndex.from_frame(samples.loc[held & samples.rgb_crc32.notna(),exact_keys])
    suspect=pd.MultiIndex.from_frame(samples[exact_keys]).isin(potential)
    blocked=samples.research_split.eq("train") & ~samples.modality.eq("robot") & suspect
    samples.loc[blocked,"research_split"]="quarantine"
    samples.loc[blocked,"exclusion_reason"]="held_rgb_crc_size_candidate"
    train_external=samples.research_split.eq("train") & ~samples.modality.eq("robot")
    assert not samples.loc[train_external,"group_id"].isin(held_groups).any()
    samples["validation_status"]="indexed_json_crc_checked_image_decode_pending"
    samples["calibration_id"]=samples.intrinsics.map(
        lambda v:hashlib.sha256(v.encode()).hexdigest() if isinstance(v,str) else None)
    samples.to_parquet(output/"manifest.parquet",index=False)
    summary=samples.groupby(["modality","original_split","research_split","matching_status","exclusion_reason"],
                            dropna=False).size().rename("rows").reset_index()
    summary.to_csv(output/"split_summary.csv",index=False)
    (output/"inventory.json").write_text(json.dumps(dict(archives=len(archives),members=len(catalog),
        extension_counts=catalog.kind.value_counts().to_dict(),uncompressed_bytes=int(catalog.bytes.sum()),
        candidate_cross_groups=cross,held_crc_candidates=int(blocked.sum())),indent=2))
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","frozen","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--workers",type=int,default=8)
    run(**vars(parser.parse_args()))
