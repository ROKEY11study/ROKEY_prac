"""Local robot observations from the frozen model and its endpoint predictors."""
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F
from ultralytics import YOLO

from ..artifacts import read_manifest
from ..contracts import JOINTS
from ..models.robot import PIXELS, Transfer, encoder, model_for
from ..preprocessing.robot import Frames, crop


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


def camera_forecast(models,pca,q,rgb):
    v=pca.transform(rgb)
    estimates=[]
    for forest,sc,head,sy in models:
        base=forest.predict(q)
        estimates.append(base+sy.inverse_transform(head.predict(sc.transform(np.c_[q,v,base]))))
    return np.mean(estimates,axis=0)


def failure_head(path):
    state=torch.load(path/"weights.pt",weights_only=True,map_location="cpu")
    width=state["0.weight"].shape[1]
    model=torch.nn.Sequential(torch.nn.Linear(width,128),torch.nn.ReLU(),torch.nn.Dropout(.1),
                              torch.nn.Linear(128,64),torch.nn.ReLU(),torch.nn.Linear(64,1))
    model.load_state_dict(state)
    model.eval()
    return model,joblib.load(path/"scalers.joblib")["input"]


def future_score(model,q,features):
    network,scale=model
    inputs=features if q is None else np.c_[q,features]
    with torch.inference_mode():
        return network(torch.from_numpy(scale.transform(inputs).astype(np.float32))).sigmoid().numpy()[:,0]


class SingleDecodeRobot(RobotInference):
    """Match the original PIL transforms with one decode per input."""

    def prepare(self, paths):
        canvas,whole,bounds,small=[],[],[],[]
        for file in paths:
            with Image.open(file) as source:
                image=source.convert("RGB")
            width,height=image.size
            ratio=640/max(width,height)
            size=(round(width*ratio),round(height*ratio))
            left,top=((640-x)//2 for x in size)
            square=Image.new("RGB",(640,640),(114,114,114))
            square.paste(image.resize(size,Image.Resampling.BILINEAR),(left,top))
            canvas.append(np.asarray(square))
            whole.append(np.asarray(image.resize((224,224),Image.Resampling.BILINEAR)))
            small.append(np.asarray(image.resize((160,160),Image.Resampling.BILINEAR)))
            bounds.append([left,top,left+size[0],top+size[1]])

        def tensor(images):
            return torch.from_numpy(np.stack(images)).permute(0,3,1,2).cuda()

        return (tensor(canvas).float().div_(255),tensor(whole).float().div_(255),
                torch.tensor(bounds,device="cuda"),tensor(small))


class RobotObservations:
    """Upload-independent local API for measured, partial and missing joint sensors."""
    def __init__(self,manifest):
        self.cfg=read_manifest(Path(manifest))
        self.model=SingleDecodeRobot(Path(self.cfg["results"]),Path(self.cfg["weights"]))
        self.alt=[joblib.load(p) for p in self.cfg["camera_forecasters"]]
        self.pca=joblib.load(self.cfg["camera_pca"])
        self.posture=joblib.load(self.cfg["posture"])
        data=pd.read_parquet(self.cfg["gallery_manifest"])
        self.gallery=data.loc[data.role.eq("train")].reset_index(drop=True)
        self.tree=cKDTree(self.posture["scaler"].transform(self.gallery[JOINTS]))
        self.future={k:failure_head(Path(p)) for k,p in self.cfg["future_failure"].items()}
        self.calibration=joblib.load(self.cfg["failure_calibrators"])

    def predict(self,path,joints=None):
        started=perf_counter()
        j=None if joints is None else np.asarray(joints,dtype=np.float32)
        if j is not None and (j.shape!=(6,) or np.isinf(j).any()):
            raise ValueError("Expected six ordered joint values (NaN for unavailable)")
        available=np.zeros(6,dtype=bool) if j is None else np.isfinite(j)
        fully_measured=bool(available.all())
        values=j[None] if fully_measured else None
        pose,rgb,out,found,detail=self.model.infer([Path(path).resolve()],values,details=True)
        effective=pose[0].copy()
        if j is not None:
            effective[available]=j[available]
        if fully_measured:
            scores,delta=out["measured"]
            scores,delta=scores[0],delta[0]
        else:
            scores=out["estimated"][0][0] if found[0] else rgb[0]
            # Partial observed joints are surfaced, while the camera endpoint model uses
            # the same all-estimated representation on which it was validated.
            delta=camera_forecast(self.alt,self.pca,pose,detail["embeddings"])[0]
        point=effective if fully_measured else pose[0]
        input_frame=pd.DataFrame([point],columns=JOINTS)
        standard=self.posture["scaler"].transform(input_frame)
        km=self.posture["kmeans"]
        cluster=int(km.predict(standard.astype(km.cluster_centers_.dtype))[0])
        posterior=self.posture["gmm"].predict_proba(self.posture["pca"].transform(standard)[:,:4])[0]
        dist,near=self.tree.query(standard,k=5)
        mask=detail["masks"][0]
        flat=mask.ravel(order="C").astype(np.uint8)
        edges=np.flatnonzero(np.diff(np.r_[0,flat,0]))
        runs=np.column_stack([edges[::2],edges[1::2]-edges[::2]])
        radius=np.asarray(self.cfg["pose_interval_half_width"])
        future_mode="measured" if fully_measured else "camera"
        future=future_score(self.future[future_mode],values,detail["embeddings"])[0]
        calibrated=None
        if future_mode in self.calibration:
            f=np.clip(future,1e-6,1-1e-6)
            calibrated=float(self.calibration[future_mode].predict_proba([[np.log(f/(1-f))]])[0,1])
        answer=dict(behavior=self.model.classes[scores.argmax()],
                    behavior_probabilities=dict(zip(self.model.classes,scores.astype(float))),
                    current_failure_score=float(sum(scores[self.model.classes.index(k)] for k in ("파지 실패","상품 이송 실패"))),
                    transfer_failure_score=float(scores[self.model.classes.index("상품 이송 실패")]),
                    future_failure_score=float(future),future_failure_calibrated=calibrated,future_failure_input=future_mode,
                    vision=dict(roi_found=bool(found[0]),mask_found=bool(detail["mask_found"][0]),
                                box_xyxy_normalized=detail["boxes"][0].tolist() if found[0] else None,
                                mask=dict(shape=list(mask.shape),order="row-major",foreground_runs=runs.tolist())),
                    joints=dict(order=JOINTS,estimate=pose[0].tolist(),reported=effective.tolist(),
                                interval90=np.c_[pose[0]-radius,pose[0]+radius].tolist()),
                    posture=dict(kmeans=cluster,gmm=int(posterior.argmax()),gmm_posterior=posterior.tolist(),
                                 neighbors=[dict(frame_id=str(self.gallery.frame_id.iloc[i]),distance=float(d))
                                            for i,d in zip(near[0],dist[0])]),
                    joint_delta=delta.tolist(),next_joints=(point+delta).tolist(),
                    sensor=dict(available=available.tolist(),model_route="measured" if fully_measured else "camera",
                                partial_values_used_in_prediction=False),
                    horizon=self.cfg["observation_horizon"])
        torch.cuda.synchronize()
        answer["latency_ms"]=(perf_counter()-started)*1000
        return answer
