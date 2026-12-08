"""Current transfer-failure classification at a validation-locked threshold."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

from aihub_fusion_followup import load_rgb
from aihub_state_pairs import JOINTS


def rates(y, pred):
    tp = np.sum(y & pred)
    fp = np.sum(~y & pred)
    return np.array([tp / max(tp + fp, 1), tp / max(y.sum(), 1),
                     2*tp / max(pred.sum()+y.sum(), 1), fp / max((~y).sum(), 1)])


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(source / "full_data/frames.parquet")
    train, val, test = (frame.role.eq(role).to_numpy() for role in ("train", "val", "test"))
    features = np.c_[frame[JOINTS].to_numpy(np.float32), load_rgb(source, frame)]
    scaler = StandardScaler().fit(features[train])
    x = scaler.transform(features)
    y = frame.behavior.to_numpy()
    positive = y == "상품 이송 실패"
    transfer = np.isin(y, ["상품 이송 실패", "상품 이송"])
    versions = {"multiclass_ovr": (train, y), "dedicated_binary": (train, positive),
                "transfer_gate": (train, transfer), "conditional_transfer": (train & transfer, positive)}
    scores = {}
    for name, (fit, labels) in versions.items():
        path = output / f"{name}.joblib"
        if path.exists():
            model = joblib.load(path)
        else:
            model = SGDClassifier(loss="log_loss", random_state=42, max_iter=30, tol=None, average=True)
            model.fit(x[fit], labels[fit])
            joblib.dump(model, path)
        target = "상품 이송 실패" if name == "multiclass_ovr" else True
        scores[name] = model.predict_proba(x)[:, list(model.classes_).index(target)]
    scores["hierarchical"] = scores["transfer_gate"] * scores["conditional_transfer"]
    scores["ensemble"] = np.mean([scores[n] for n in ("multiclass_ovr", "dedicated_binary", "hierarchical")], axis=0)
    joblib.dump(scaler, output / "scaler.joblib")
    rows, curves = [], []
    for name in ("multiclass_ovr", "dedicated_binary", "hierarchical", "ensemble"):
        score = scores[name]
        p, r, thresholds = precision_recall_curve(positive[val], score[val])
        candidates = np.flatnonzero((p[:-1] >= .35) & (r[:-1] > 0))
        if len(candidates):
            f1 = 2*p[candidates]*r[candidates]/(p[candidates]+r[candidates])
            threshold = thresholds[candidates[f1.argmax()]]
        else:
            threshold = np.nextafter(1., 2.)
        metrics = rates(positive[val], score[val] >= threshold)
        rows.append(dict(candidate=name, role="val", threshold=threshold, positives=int(positive[val].sum()),
                         ap=average_precision_score(positive[val], score[val]),
                         **dict(zip(("precision", "recall", "f1", "fpr"), metrics))))
        curves.append(pd.DataFrame(dict(candidate=name, role="val", precision=p, recall=r)))
    chosen = max(rows, key=lambda row: (row["f1"], row["ap"]))
    score = scores[chosen["candidate"]][test]
    truth = positive[test]
    pred = score >= chosen["threshold"]
    pd.DataFrame(dict(manifest_index=np.flatnonzero(test), frame_id=frame.frame_id[test].to_numpy(),
                      actual=truth, predicted=pred, score=score)).to_parquet(
                          output / "historical_test_predictions.parquet", index=False)
    groups = frame.video_id[test].to_numpy()
    _, inverse = np.unique(groups, return_inverse=True)
    subsets = pd.Series(np.arange(len(groups))).groupby(inverse).apply(np.asarray).tolist()
    rng = np.random.default_rng(42)
    bootstrap = []
    for _ in range(500):
        idx = np.concatenate([subsets[k] for k in rng.integers(len(subsets), size=len(subsets))])
        if truth[idx].any():
            bootstrap.append(np.r_[rates(truth[idx], pred[idx]), average_precision_score(truth[idx], score[idx])])
    columns = ("precision", "recall", "f1", "fpr", "ap")
    interval = {f"{metric}_{suffix}": value for suffix, confidence in zip(("lo", "hi"), (.025, .975))
                for metric, value in zip(columns, np.quantile(bootstrap, confidence, axis=0))}
    rows.append(dict(candidate=chosen["candidate"], role="historical_test", threshold=chosen["threshold"],
                     positives=int(truth.sum()),
                     **dict(zip(columns, np.r_[rates(truth, pred), average_precision_score(truth, score)])), **interval))
    p, r, _ = precision_recall_curve(truth, score)
    curves.append(pd.DataFrame(dict(candidate=chosen["candidate"], role="historical_test", precision=p, recall=r)))
    result = pd.DataFrame(rows)
    result.to_csv(output / "rare.csv", index=False)
    result.to_parquet(output / "rare.parquet", index=False)
    pd.concat(curves).to_parquet(output / "pr_curves.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
