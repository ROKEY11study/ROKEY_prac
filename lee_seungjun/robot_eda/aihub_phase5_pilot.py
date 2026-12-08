"""Paper-inspired adaptation pilots with a fixed video-group split."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from aihub_loss_ablation import inputs
from aihub_state_pairs import JOINTS


def rank_loss(z, q):
    distance = torch.cdist(q, q, p=1)
    similarity = -torch.cdist(z, z)
    keep = ~torch.eye(len(q), dtype=torch.bool, device=q.device)
    distance = distance[keep].reshape(len(q), -1)
    similarity = similarity[keep].reshape(len(q), -1)
    order = torch.argsort(distance, descending=True)
    distance = distance.gather(1, order)
    similarity = similarity.gather(1, order)
    positions = torch.arange(distance.shape[1], device=q.device).expand_as(order)
    end = torch.cat([distance[:, :-1] != distance[:, 1:], torch.ones_like(keep[:, :1])], 1)
    ends = torch.where(end, positions, distance.shape[1])
    ends = ends.flip(1).cummin(1).values.flip(1)
    return (torch.logcumsumexp(similarity / 2, dim=1).gather(1, ends) - similarity / 2).mean()


def density_weights(q, fit):
    columns = []
    for i in range(q.shape[1]):
        edges = np.linspace(q[fit, i].min(), q[fit, i].max(), 41)
        bins = np.clip(np.searchsorted(edges[1:-1], q[:, i]), 0, 39)
        smooth = gaussian_filter1d(np.bincount(bins[fit], minlength=40).astype(float), 2.)
        raw = 1 / np.maximum(smooth[bins], 1.)
        columns.append(np.clip(raw / raw[fit].mean(), .2, 5.))
    result = np.column_stack(columns)
    return (result / result[fit].mean(axis=0)).astype(np.float32)


def rare_rates(truth, chosen, score):
    tp = (truth & chosen).sum()
    return dict(ap=average_precision_score(truth,score),precision=tp/max(chosen.sum(),1),
                recall=tp/max(truth.sum(),1),fpr=(chosen & ~truth).sum()/max((~truth).sum(),1))


def run(source, output, task):
    output.mkdir(parents=True, exist_ok=True)
    frame, raw, q, _, _ = inputs(source, "pose")
    train, val = (frame.role.eq(role).to_numpy() for role in ("train", "val"))
    if frame.groupby("video_id").role.nunique().max() != 1:
        raise ValueError("Video split leakage")
    if task == "rank":
        raw = raw[:, :512].copy()
    sc = StandardScaler().fit(q[train])
    xs = StandardScaler().fit(raw[train])
    x = torch.as_tensor(xs.transform(raw), device="cuda")
    target = torch.as_tensor(sc.transform(q), device="cuda")
    labels, classes = pd.factorize(frame.behavior, sort=True)
    y = torch.as_tensor(labels, device="cuda")
    minority = list(classes).index("상품 이송 실패")
    grasp = list(classes).index("파지 실패")
    count = torch.bincount(y[train]).float()
    prior = (count / count.sum()).log()
    wt = torch.as_tensor(density_weights(q, train), device="cuda")
    rng = np.random.default_rng(42)
    gallery = rng.choice(np.flatnonzero(train), 16000, replace=False)
    validation = np.flatnonzero(val)
    if task == "rank":
        validation = rng.choice(validation, 4000, replace=False)
    reference_joint = sc.transform(q)
    oracle = NearestNeighbors(n_neighbors=20).fit(reference_joint[gallery]).kneighbors(
        reference_joint[validation], return_distance=False)
    modes = {"rank": ("frozen", "regression", "rnc", "rnc_regression"),
             "pose": ("mse", "mae", "huber", "smooth_l1", "lds_mse", "lds_mae", "lds_huber"),
             "rare": ("ce", "weighted_ce", "focal", "balanced", "logit_train", "crt", "ldam", "ldam_drw")}[task]
    rows = []
    bins_summary = []
    for seed in (42, 43):
        gen = np.random.default_rng(seed)
        fit = gen.choice(np.flatnonzero(train), 24000 if task != "rare" else 48000, replace=False)
        for mode in modes:
            start = monotonic()
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            encoder = nn.Sequential(nn.Linear(raw.shape[1], 128), nn.GELU(), nn.Linear(128, 32)).cuda()
            head = nn.Linear(raw.shape[1] if mode == "crt" else 32, len(classes) if task == "rare" else 6).cuda()
            optimizer = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=.001)
            scaler = torch.amp.GradScaler("cuda")
            path = output / f"{mode}_{seed}.pt"
            state = None
            if path.exists():
                state = torch.load(path, weights_only=True)
                encoder.load_state_dict(state["encoder"])
                head.load_state_dict(state["head"])
            elif mode != "frozen":
                for epoch in range(5):
                    encoder.train(mode != "crt")
                    ids = gen.permutation(fit)
                    if mode == "crt":
                        weights = 1 / np.bincount(labels[fit])[labels[fit]]
                        ids = gen.choice(fit, len(fit), replace=True, p=weights/weights.sum())
                    for idx in np.array_split(ids, int(np.ceil(len(ids)/(192 if task == "rank" else 512)))):
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", torch.float16):
                            z = encoder(x[idx]) if mode != "crt" else x[idx]
                            p = head(z)
                        if task == "rare":
                            logits = p.float()
                            truth = y[idx]
                            if mode in ("balanced", "logit_train"):
                                logits = logits + (prior if mode == "balanced" else .5*prior)
                            weight = None
                            if mode in ("ldam", "ldam_drw"):
                                margin = count.pow(-.25)
                                logits = 30*(logits - F.one_hot(truth, len(classes))*margin[truth, None]*(.5/margin.max()))
                                if mode == "ldam_drw" and epoch >= 3:
                                    weight = -torch.expm1(count * np.log(.9999)).reciprocal()
                                    weight = weight/weight.mean()
                            if mode == "weighted_ce":
                                weight = (count / count.mean()).rsqrt()
                            if mode == "focal":
                                ce = F.cross_entropy(logits, truth, reduction="none")
                                loss = ((1-(-ce).exp()).square()*ce).mean()
                            else:
                                loss = F.cross_entropy(logits, truth, weight=weight)
                        else:
                            error = p.float() - target[idx]
                            if task == "rank":
                                loss = error.square().mean()
                                if mode == "rnc":
                                    loss = rank_loss(z.float(), target[idx])
                                if mode == "rnc_regression":
                                    loss = loss + .5*rank_loss(z.float(), target[idx])
                            else:
                                errors = {"mse": error.square, "mae": error.abs,
                                          "huber": lambda: F.huber_loss(p.float(),target[idx],reduction="none"),
                                          "smooth_l1": lambda: F.smooth_l1_loss(p.float(),target[idx],beta=.5,reduction="none")}
                                loss = (errors[mode.removeprefix("lds_")]()*(wt[idx] if mode.startswith("lds") else 1.)).mean()
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                state = dict(encoder=encoder.state_dict(), head=head.state_dict(), optimizer=optimizer.state_dict(),
                             scaler=scaler.state_dict(), seconds=monotonic()-start)
                pending = path.with_suffix(".tmp")
                torch.save(state, pending)
                pending.replace(path)
            encoder.eval()
            with torch.inference_mode():
                if task == "rank":
                    ids = np.r_[gallery, validation]
                    z = (x[ids] if mode == "frozen" else encoder(x[ids])).cpu().numpy()
                    query = z[len(gallery):]
                    neighbors = NearestNeighbors(n_neighbors=20).fit(z[:len(gallery)]).kneighbors(query, return_distance=False)
                    row = {}
                    for k in (1, 5, 10, 20):
                        row[f"recall{k}"] = (oracle[:, :k, None] == neighbors[:, None, :k]).any(axis=2).mean()
                    row["pose_distance10"] = np.linalg.norm(reference_joint[gallery[neighbors[:, :10]]]
                                                            -reference_joint[validation,None],axis=2).mean()
                    a,b=np.random.default_rng(42).integers(len(validation),size=(2,10000))
                    row["spearman"]=spearmanr(np.linalg.norm(query[a]-query[b],axis=1),
                                             np.linalg.norm(reference_joint[validation[a]]-reference_joint[validation[b]],axis=1)).statistic
                elif task == "pose":
                    pred = sc.inverse_transform(head(encoder(x[validation])).cpu().numpy())
                    error = np.abs(q[validation]-pred)
                    row=dict(mae=error.mean(),rmse=np.sqrt(np.square(error).mean()),j6=error[:,-1].mean(),
                             j6_p95=np.quantile(error[:,-1],.95),j6_p99=np.quantile(error[:,-1],.99))
                    row.update({f"j{i+1}_mae":e for i,e in enumerate(error.mean(axis=0))})
                    if mode in ("huber","lds_huber"):
                        for k,joint in enumerate(JOINTS):
                            edges=np.linspace(q[train,k].min(),q[train,k].max(),41)
                            counts=np.histogram(q[train,k],bins=edges)[0]
                            bins=np.searchsorted(edges[1:-1],q[validation,k])
                            for pos in range(40):
                                use=bins==pos
                                if use.any():
                                    e=error[use,k]
                                    bins_summary.append(dict(mode=mode,seed=seed,joint=joint,bin=pos,
                                                             low=edges[pos],high=edges[pos+1],train_count=counts[pos],
                                                             rows=int(use.sum()),mae=e.mean(),rmse=np.sqrt(np.square(e).mean())))

                else:
                    inputs_val = x[validation] if mode == "crt" else encoder(x[validation])
                    logits = head(inputs_val)
                    every = (0., .25, .5, 1.) if mode == "ce" else (0.,)
                    for tau in every:
                        score = (logits - tau*prior).softmax(1).cpu().numpy()
                        truth = labels[validation] == minority
                        precision, recall, thresholds = precision_recall_curve(truth,score[:,minority])
                        viable = np.flatnonzero((precision[:-1] >= .35) & (recall[:-1]>0))
                        match = int(viable[np.argmax(recall[viable])]) if len(viable) else -1
                        row = dict(macro_f1=f1_score(labels[validation],score.argmax(1),average="macro"),
                                   ap=average_precision_score(truth,score[:,minority]),
                                   grasp_ap=average_precision_score(labels[validation]==grasp,score[:,grasp]),
                                   threshold=thresholds[match] if match>=0 else 2.,
                                   precision=precision[match] if match>=0 else 0.,
                                   recall=recall[match] if match>=0 else 0., tau=tau)
                        rows.append(dict(task=task, mode=mode, seed=seed, role="val", **row))
            if task != "rare":
                rows.append(dict(task=task, mode=mode, seed=seed, role="val", **row))
            rows[-1]["seconds"] = state["seconds"] if state else 0.
            rows[-1]["vram_mib"] = torch.cuda.max_memory_allocated()/2**20
            print(rows[-1], flush=True)
    if task == "rare":
        table = pd.DataFrame(rows)
        by_candidate = table.groupby(["mode","tau"])[["ap","recall"]].mean()
        winner = by_candidate.sort_values(["ap","recall"],ascending=False).index[0]
        test = np.flatnonzero(frame.role.eq("test"))
        examples = []
        curves = []
        for mode,tau in dict.fromkeys([("ce",0.),winner]):
            for key in table.loc[table["mode"].eq(mode)&table.tau.eq(tau)].itertuples():
                payload = torch.load(output / f"{mode}_{key.seed}.pt",weights_only=True)
                encoder.load_state_dict(payload["encoder"])
                classifier = nn.Linear(raw.shape[1] if mode == "crt" else 32,len(classes)).cuda()
                classifier.load_state_dict(payload["head"])
                with torch.inference_mode():
                    logits = classifier(x[test] if mode=="crt" else encoder(x[test]))
                    scores = (logits-tau*prior).softmax(1).cpu().numpy()
                truth = labels[test] == minority
                chosen = scores[:,minority]>=key.threshold
                p,r,_=precision_recall_curve(truth,scores[:,minority])
                metrics=rare_rates(truth,chosen,scores[:,minority])
                _, groups=np.unique(frame.video_id.iloc[test],return_inverse=True)
                idxs=pd.Series(np.arange(len(groups))).groupby(groups).apply(np.asarray).tolist()
                boot=[]
                rng_ci=np.random.default_rng(42)
                for _ in range(300):
                    idx=np.concatenate([idxs[j] for j in rng_ci.integers(len(idxs),size=len(idxs))])
                    if truth[idx].any():
                        boot.append(list(rare_rates(truth[idx],chosen[idx],scores[idx,minority]).values()))
                interval={f"{metric}_{suffix}":value for suffix,a in zip(("lo","hi"),np.quantile(boot,[.025,.975],axis=0))
                          for metric,value in zip(metrics,a)}
                rows.append(dict(task=task,mode=mode,seed=key.seed,role="historical_test",tau=tau,
                                 threshold=key.threshold, positives=int(truth.sum()),
                                 macro_f1=f1_score(labels[test],scores.argmax(1),average="macro"),
                                 grasp_ap=average_precision_score(labels[test]==grasp,scores[:,grasp]),
                                 **metrics,**interval))
                examples.append(pd.DataFrame(dict(frame_id=frame.frame_id.iloc[test].to_numpy(),
                                                   mode=mode,seed=key.seed,tau=tau,actual=truth,
                                                   predicted=chosen,score=scores[:,minority])))
                curves.append(pd.DataFrame(dict(mode=mode,seed=key.seed,tau=tau,precision=p,recall=r)))
        pd.concat(examples).to_parquet(output/"test_predictions.parquet",index=False)
        pd.concat(curves).to_parquet(output/"pr_curves.parquet",index=False)
    table = pd.DataFrame(rows)
    table.to_csv(output/"results.csv", index=False)
    table.to_parquet(output/"results.parquet", index=False)
    if bins_summary:
        pd.DataFrame(bins_summary).to_parquet(output/"density_error.parquet",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("task", choices=("rank", "rare", "pose"))
    run(**vars(parser.parse_args()))
