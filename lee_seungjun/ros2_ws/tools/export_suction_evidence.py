#!/usr/bin/env python3
"""Summarize measured episodes and recover placement frames from the recorded MCAP."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from sensor_msgs.msg import Image
from std_msgs.msg import String

from suction_sim.geometry import image_array, stamp_ns
from suction_sim.smoke import png


def paired(frame, path):
    frame.to_csv(path.with_suffix(".csv"),index=False)
    frame.to_parquet(path.with_suffix(".parquet"),index=False)


def summarize(root):
    files=sorted(root.glob("*_results.csv"))
    results=pd.concat([pd.read_csv(path) for path in files],ignore_index=True)
    records=[json.loads(s) for path in sorted(root.glob("*_events.jsonl")) for s in path.read_text().splitlines()]
    rows=[]
    for condition,group in results.groupby("condition"):
        events=[x for x in records if x["condition"]==condition]
        timings=[x["planning_ms"] for x in events if "planning_ms" in x]
        vision=[x["inference_latency_ms"] for x in events if "inference_latency_ms" in x]
        misses=[x["reason"] for x in events if x["stage"]=="Failed"]
        observation_to_action=[]
        for episode in group.episode:
            candidates=[x for x in events if x["episode"]==episode]
            observation=next((x for x in candidates if x["stage"]=="Perception"),None)
            command=next((x for x in candidates if x["stage"]=="Approach"),None)
            if observation and command:
                observation_to_action.append((command["sim_ns"]-observation["observation_stamp"])/1e6)
        try_count=group.candidate_attempts.sum()
        summary=dict(condition=condition,episodes=len(group),successful=int(group.status.eq("success").sum()),
                     successful_placements=int(group.placed.sum()),attached=int(group.attached.sum()),
                     lifted=int(group.lifted.sum()),detected=int(group.detected.sum()),
                     candidate_episodes=int(group.candidate_attempts.gt(0).sum()),candidate_attempts=int(try_count),
                     ik_solutions=int(group.ik_solutions.sum()),issued_trajectories=int(group.issued_trajectories.sum()),
                     collision_rejections=int(group.collision_or_constraint.sum()),
                     mean_episode_seconds=group.wall_seconds.mean(),
                     success_rate=group.status.eq("success").mean(),failures=json.dumps(misses,ensure_ascii=False))
        for stem,values in (("planning",timings),("perception_e2e",vision),("sensor_to_first_approach",observation_to_action)):
            if values:
                summary[stem+"_p50_ms"],summary[stem+"_p95_ms"]=np.quantile(values,[.5,.95])
        rows.append(summary)
    paired(results,root/"all_episodes")
    paired(pd.DataFrame(rows),root/"comparison_summary")
    return records


def placement_frames(root,records):
    selected={}
    for row in records:
        if row["stage"]=="Verify_placement" and row["condition"] not in selected:
            selected[row["condition"]]=row
    reader=SequentialReader()
    reader.open(StorageOptions(uri=str(root/"bag"),storage_id="mcap"),ConverterOptions("cdr","cdr"))
    images={"/product_camera/image_raw":"product","/robot_camera/image_raw":"robot"}
    pending={(condition,name) for condition in selected for name in images.values()}
    evidence=[]
    while reader.has_next() and pending:
        topic,packet,_=reader.read_next()
        if topic not in images:
            continue
        msg=deserialize_message(packet,Image)
        t=stamp_ns(msg.header.stamp)
        for condition,event in selected.items():
            key=(condition,images[topic])
            if key in pending and 0<=t-event["sim_ns"]<=1_000_000_000:
                path=root/f"{condition}_placed_{images[topic]}.png"
                png(path,image_array(msg))
                pending.remove(key)
                evidence.append(dict(condition=condition,camera=images[topic],stamp_ns=t,
                    placement_stamp_ns=event["sim_ns"],object_world_xyz=event["object_world_xyz"],file=str(path)))
    (root/"image_evidence.json").write_text(json.dumps(evidence,indent=2)+"\n")


def model_observations(root):
    rows=[]
    for recording in ("bag","ml_bag"):
        source=root/recording
        if not (source/"metadata.yaml").is_file():
            continue
        reader=SequentialReader()
        reader.open(StorageOptions(uri=str(source),storage_id="mcap"),ConverterOptions("cdr","cdr"))
        while reader.has_next():
            topic,packet,_=reader.read_next()
            if topic!="/cell/perception":
                continue
            obs=json.loads(deserialize_message(packet,String).data)
            inferred=obs.get("inference") or {}
            product=inferred.get("product_observation") or {}
            robot=inferred.get("robot_observation") or {}
            rows.append(dict(recording=recording,stamp_ns=obs["stamp_ns"],valid=obs["valid"],latency_ms=obs["latency_ms"],
                             rgb_depth_skew_ns=obs["rgb_depth_skew_ns"],classes=len(product.get("product_categories",[])),
                             geometric_candidates=len(obs["geometry"]),ml_candidates=len(obs["ml"]),
                             robot_behavior=robot.get("behavior"),error=inferred.get("error")))
    if rows:
        paired(pd.DataFrame(rows),root/"perception_frames")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    p=parser.parse_args().results
    events=summarize(p)
    if (p/"bag/metadata.yaml").is_file():
        placement_frames(p,events)
        model_observations(p)
