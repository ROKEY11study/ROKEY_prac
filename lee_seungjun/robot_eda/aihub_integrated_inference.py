"""Run the existing robot perception and next-state checkpoints together."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from torch.nn import functional as F
from ultralytics import YOLO

from aihub_cnn_finetune import PIXELS, Transfer, encoder
from aihub_mask_features import crop
from aihub_state_pairs import JOINTS
from aihub_vision_features import Frames
from aihub_vision_behavior import model_for


class RobotInference:
    def __init__(self, results, weights, separate_detector=False):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        self.detector = YOLO(str(results/"study/full_detect/fit/weights/best.pt")) if separate_detector else None
        self.segmenter = YOLO(str(results/"extension/full_seg/fit/weights/best.pt"))
        action = results/"followup/cnn_full/action"
        pose = results/"followup/cnn_full/pose"
        self.classes = json.loads((action/"lock.json").read_text())["classes"]
        self.q_action = joblib.load(action/"joint_scaler.joblib")
        self.q_pose = joblib.load(pose/"joint_scaler.joblib")
        self.fusion = Transfer("resnet18","partial","joints_rgb_mask","action",len(self.classes),weights).cuda().eval()
        self.fusion.load_state_dict(torch.load(action/"resnet18_partial_joints_rgb_mask_42/best.pt",
                                               map_location="cpu", weights_only=True))
        rgb_dir = results/"extension/comparison/behavior/E_rgb_42"
        spec = json.loads((rgb_dir/"completed.json").read_text())["spec"]
        self.rgb = model_for(512,len(self.classes),spec["cfg"]).cuda().eval()
        self.rgb.load_state_dict(torch.load(rgb_dir/"weights.pt",map_location="cpu",weights_only=True))
        self.rgb_scaler = joblib.load(rgb_dir/"scaler.joblib")
        self.pose = Transfer("resnet18","partial","roi","pose",6,weights).cuda().eval()
        state = torch.load(results/"phase4/j6/smooth_l1.pt",map_location="cpu",weights_only=True)
        self.pose.load_state_dict(state["model"])
        self.features = encoder("resnet18","frozen",weights)[0].cuda().eval().to(memory_format=torch.channels_last)
        residual = results/"phase4/residual"
        self.pca = joblib.load(residual/"pca.joblib")
        self.forest,self.x_scale,self.correction,self.y_scale = joblib.load(residual/"gap0.joblib")

    def prepare(self, paths):
        dataset = Frames(paths,Path("/"),640)
        batch = [dataset[i] for i in range(len(paths))]
        images = []
        for path in paths:
            with Image.open(path) as im:
                array = np.array(im.convert("RGB").resize((PIXELS,PIXELS),Image.Resampling.BILINEAR))
            images.append(torch.from_numpy(array).permute(2,0,1))
        canvas,whole,bounds = (torch.stack(x).cuda() for x in zip(*batch))
        return canvas.float().div_(255),whole.float().div_(255),bounds,torch.stack(images).cuda()

    @torch.inference_mode()
    def observations(self, paths):
        canvas,whole,bounds,small = self.prepare(paths)
        settings = dict(conf=.25,classes=[0],max_det=1,device=0,quantize=16,verbose=False)
        segmentation = self.segmenter.predict(canvas,**settings)
        detections = segmentation if self.detector is None else self.detector.predict(canvas,**settings)
        masks = torch.stack([r.masks.data[0].bool() if r.masks is not None
                             else torch.zeros_like(canvas[0,0],dtype=torch.bool) for r in segmentation])
        prior_mask = crop(masks[:,None].float(),bounds).ge(.5)
        mask = F.interpolate(prior_mask.float(),size=(80,80),mode="nearest")
        boxes = torch.stack([d.boxes.xyxy[0] if len(d.boxes) else b for d,b in zip(detections,bounds)])
        low = torch.maximum(boxes[:,:2],bounds[:,:2])
        high = torch.minimum(boxes[:,2:],bounds[:,2:])
        found = torch.tensor([bool(len(r.boxes)) for r in detections],device="cuda") & (high-low).ge(2).all(1)
        size = bounds[:,2:]-bounds[:,:2]
        boxes = ((torch.cat([low,high],1)-bounds[:,:2].repeat(1,2))/size.repeat(1,2)*PIXELS).clamp(0,PIXELS)
        boxes = torch.where(found[:,None],boxes,boxes.new_tensor([0,0,PIXELS,PIXELS]))
        return whole,small,mask,boxes,found,masks

    @torch.inference_mode()
    def infer(self, paths, measured=None, *, details=False):
        if measured is not None:
            measured = np.asarray(measured,dtype=np.float32)
            if measured.shape != (len(paths),6) or not np.isfinite(measured).all():
                raise ValueError("Expected six finite measured joints per frame")
        whole,small,mask,boxes,found,masks = self.observations(paths)
        with torch.autocast("cuda",torch.float16):
            raw_pose = self.pose(small,mask,boxes,found,None).float().cpu().numpy()
            estimated = self.q_pose.inverse_transform(raw_pose)
            embeddings = self.features(((whole-self.fusion.mean)/self.fusion.std)
                                       .contiguous(memory_format=torch.channels_last)).half().float().cpu().numpy()
            rgb_x = torch.from_numpy(self.rgb_scaler.transform(embeddings).astype(np.float32)).cuda()
            rgb_only = self.rgb(rgb_x).float().softmax(1).cpu().numpy()
            visual = self.pca.transform(embeddings)
            outcomes = {}
            for source,joints in (("estimated",estimated),("measured",measured)):
                if joints is None:
                    continue
                q = torch.from_numpy(self.q_action.transform(joints)).cuda()
                scores = self.fusion(small,mask,boxes,found,q).float().softmax(1).cpu().numpy()
                base = self.forest.predict(joints)
                residual = self.correction.predict(self.x_scale.transform(np.c_[joints,visual,base]))
                delta = base+self.y_scale.inverse_transform(residual)
                outcomes[source] = (scores,delta)
        result = estimated,rgb_only,outcomes,found.cpu().numpy()
        if details:
            return (*result,dict(boxes=(boxes/PIXELS).cpu().numpy(),masks=mask[:,0].bool().cpu().numpy(),
                                 embeddings=embeddings,mask_found=masks.flatten(1).any(1).cpu().numpy()))
        return result

    def predict(self, path, measured=None):
        actual = None if measured is None else [measured]
        estimated,rgb,outcomes,found = self.infer([Path(path)],actual)
        source = "measured" if measured is not None else "estimated"
        fusion,delta = outcomes[source]
        use_fusion = measured is not None or bool(found[0])
        scores = fusion[0] if use_fusion else rgb[0]
        current = np.asarray(measured if measured is not None else estimated[0])
        return dict(joint_source=source, roi_found=bool(found[0]), joints=current.tolist(),
                    visual_joint_estimate=estimated[0].tolist(),
                    action_input=f"rgb_mask_{source}_joints" if use_fusion else "rgb",
                    behavior=self.classes[scores.argmax()],
                    behavior_scores=dict(zip(self.classes,scores.astype(float))),
                    transfer_failure_score=float(scores[self.classes.index("상품 이송 실패")]),
                    delta_joints=delta[0].tolist(), next_joints=(current+delta[0]).tolist())


def evaluate(results, weights, output, size):
    base=results/"extension/full_data"
    frame=pd.read_parquet(base/"frames.parquet").set_index("frame_id")
    pairs=pd.read_parquet(results/"extension/pairs/pairs.parquet").query("role == 'val'").set_index("frame_id_t")
    val=frame.query("role == 'val'")
    rare=val.index[val.behavior.eq("상품 이송 실패")]
    ordinary=val.index[~val.index.isin(rare)]
    rng=np.random.default_rng(42)
    sample=val.loc[list(rng.choice(ordinary,min(size,len(ordinary)),replace=False))+list(rare)]
    ids=sample.index.union(pairs.index)
    cohort=val.loc[ids]
    joint=cohort[JOINTS].to_numpy(np.float32)
    timings=[]
    rows=[]
    for separate in (False,True):
        system=RobotInference(results,weights,separate)
        paths=[base/"images/val"/f"{idx}.jpg" for idx in ids]
        system.infer(paths[:1],joint[:1])
        parts=[]
        started=perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for i in range(0,len(paths),16):
            parts.append(system.infer(paths[i:i+16],joint[i:i+16]))
        elapsed=perf_counter()-started
        timing=dict(separate_detector=separate,frames=len(ids),seconds=elapsed,
                    ms_frame=1000*elapsed/len(ids),peak_vram_mib=torch.cuda.max_memory_allocated()/2**20)
        timings.append(timing)
        pose=np.concatenate([p[0] for p in parts])
        detected=np.concatenate([p[3] for p in parts])
        positions=ids.get_indexer(sample.index)
        pi=ids.get_indexer(pairs.index)
        target=pairs[[f"delta_{j}" for j in JOINTS]].to_numpy()
        truth=sample.behavior.to_numpy()
        truth_fail=truth=="상품 이송 실패"
        for mode in ("measured","estimated","rgb"):
            if mode=="rgb":
                scores=np.concatenate([p[1] for p in parts])
                delta=None
            else:
                scores=np.concatenate([p[2][mode][0] for p in parts])
                delta=np.concatenate([p[2][mode][1] for p in parts])
            test=scores[positions]
            failure=test[:,system.classes.index("상품 이송 실패")]
            precision,recall,cut=precision_recall_curve(truth_fail,failure)
            eligible=np.flatnonzero((precision[:-1]>=.35)&(recall[:-1]>0))
            idx=eligible[np.argmax(recall[eligible])] if len(eligible) else None
            rows.append(dict(separate_detector=separate,mode=mode,classification_rows=len(sample),
                             failure_positives=int(truth_fail.sum()),macro_f1=f1_score(truth,np.asarray(system.classes)[test.argmax(1)],average="macro"),
                             pilot_failure_ap=average_precision_score(truth_fail,failure),
                             pilot_failure_threshold=None if idx is None else cut[idx],
                             pilot_failure_precision=0 if idx is None else precision[idx],
                             pilot_failure_recall=0 if idx is None else recall[idx],
                             roi_found=detected.mean(),pose_mae=np.abs(pose-joint).mean(),
                             j6_mae=np.abs(pose[:,5]-joint[:,5]).mean(),
                             pair_rows=len(pairs),delta_rmse=None if delta is None else np.sqrt(np.square(delta[pi]-target).mean())))
        del system,parts
        torch.cuda.empty_cache()
    output.mkdir(parents=True,exist_ok=True)
    for name,data in (("comparison",rows),("timings",timings)):
        table=pd.DataFrame(data)
        table.to_csv(output/f"{name}.csv",index=False)
        table.to_parquet(output/f"{name}.parquet",index=False)
        print(table.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("/workspace/results/aihub_vision"))
    parser.add_argument("--weights",type=Path,default=Path("/workspace/models/aihub_vision"))
    sub=parser.add_subparsers(dest="command",required=True)
    predict=sub.add_parser("predict")
    predict.add_argument("image",type=Path)
    predict.add_argument("--joints",type=float,nargs=6)
    predict.add_argument("--separate-detector",action="store_true")
    pilot=sub.add_parser("evaluate")
    pilot.add_argument("output",type=Path)
    pilot.add_argument("--samples",type=int,default=512)
    args=parser.parse_args()
    if args.command=="predict":
        result=RobotInference(args.results,args.weights,args.separate_detector).predict(args.image.resolve(),args.joints)
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    else:
        evaluate(args.results,args.weights,args.output,args.samples)
