"""Compare image-only action probes after caption alignment on unseen CR domains."""
import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from aihub_suction_caption import CaptionRGB, normalized_text


def linked_captions(output):
    columns = ["sample_id", "group_id", "modality", "research_split", "CR_code", "caption_link", "caption", "behavior",
               "product_class", "rgb_archive_path", "rgb_archive_member", "rgb_member_id"]
    full = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=columns)
    captions = full.loc[full.modality.eq("caption") & full.caption_link.isin(["sha256", "pixels"])].dropna(subset="caption")
    matches = pd.read_parquet(output / "caption_links.parquet", columns=["sample_id", "linked_sample_ids"])
    matches = matches.explode("linked_sample_ids").dropna(subset="linked_sample_ids")
    target = full.loc[full.modality.isin(["robot", "product"]),
                      ["sample_id", "modality", "group_id", "research_split", "CR_code", "behavior", "product_class"]]
    target = target.rename(columns={"sample_id": "linked_sample_ids"})
    bound = matches.merge(target, on="linked_sample_ids", validate="many_to_one")
    join_fields = ["modality", "group_id", "research_split", "CR_code", "behavior", "product_class"]
    unique = bound[['sample_id', *join_fields]].drop_duplicates()
    unique = unique.drop_duplicates("sample_id", keep=False).set_index("sample_id")
    resolved = captions.join(unique.add_prefix("linked_"), on="sample_id", validate="one_to_one")
    good = resolved.CR_code.eq(resolved.linked_CR_code) & resolved.research_split.eq(resolved.linked_research_split)
    resolved = resolved.loc[good].copy()
    resolved["normalized"] = resolved.caption.map(normalized_text)
    return resolved.loc[resolved.normalized.ne("")]


def choose_rows(frame, output):
    protocol = pd.read_csv(output / "domain_protocol_verified/product_domain_holdout_summary.csv").query("axis == 'CR_code'")
    final = protocol.held_final.unique().item()
    development = protocol.held_development.unique().item()
    allowed = frame.loc[frame.research_split.eq("train") & ~frame.linked_CR_code.isin([development, final])]
    hold = frame.loc[frame.research_split.isin(["holdout", "test", "val"]) & frame.linked_CR_code.isin([development, final])]
    excluded = set(hold.group_id) | set(hold.linked_group_id)
    allowed = allowed.loc[~allowed.group_id.isin(excluded) & ~allowed.linked_group_id.isin(excluded)]
    allowed = allowed.sample(frac=1, random_state=62).drop_duplicates("linked_group_id").drop_duplicates("normalized")
    train = pd.concat([allowed.loc[allowed.linked_modality.eq(origin)].head(n)
                       for origin, n in (("robot", 1400), ("product", 700))])
    subsets = [train.assign(domain_role="train")]
    for role, code in (("development", development), ("holdout", final)):
        held = hold.loc[hold.linked_CR_code.eq(code)].sample(frac=1, random_state=62).drop_duplicates("linked_group_id")
        subsets.append(held.assign(domain_role=role))
    selected = pd.concat(subsets).reset_index(drop=True)
    for field in ("group_id", "linked_group_id"):
        if selected.groupby(field).domain_role.nunique().gt(1).any():
            raise ValueError(f"Caption domains overlap by {field}")
    if len(train) != 2100 or selected.loc[selected.domain_role.eq("holdout"), "linked_behavior"].notna().sum() < 100:
        raise ValueError("Insufficient disjoint Caption support for the planned comparison")
    return selected


@torch.inference_mode()
def image_features(data, work, selected, weights):
    cache = work / "image_features.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if np.array_equal(saved["ids"], selected.sample_id.to_numpy(dtype=str)):
                return saved["features"]
    visual = resnet18()
    visual.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    visual.fc = nn.Identity()
    visual.cuda().eval()
    mean = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
    gathered = []
    with torch.autocast("cuda", torch.float16):
        for split, subset in selected.groupby("research_split", sort=False):
            ordered = subset.sort_values(["rgb_archive_path", "rgb_member_id"])
            dataset = CaptionRGB(data, ordered, split, size=224)
            loader = DataLoader(dataset, batch_size=64, num_workers=4, prefetch_factor=2)
            chunks = [visual((batch["rgb"].cuda().permute(0, 3, 1, 2).float()/255-mean)/std).float().cpu().numpy()
                      for batch in loader]
            gathered.append(pd.DataFrame(np.concatenate(chunks), index=ordered.sample_id))
    features = pd.concat(gathered).loc[selected.sample_id].to_numpy()
    np.savez(cache, ids=selected.sample_id.to_numpy(dtype=str), features=features)
    return features


def train_alignment(image, text, chosen, seed, work):
    torch.manual_seed(seed)
    ih = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 64)).cuda()
    th = nn.Sequential(nn.Linear(128, 192), nn.GELU(), nn.Linear(192, 64)).cuda()
    optimizer = torch.optim.AdamW([*ih.parameters(), *th.parameters()], lr=.002, weight_decay=.01)
    image = torch.tensor(image, dtype=torch.float32, device="cuda")
    text = torch.as_tensor(text, dtype=torch.float32, device="cuda")
    chosen = torch.as_tensor(chosen, device="cuda")
    for _ in range(24):
        for index in chosen[torch.randperm(len(chosen), device="cuda")].split(128):
            logits = F.normalize(ih(image[index])) @ F.normalize(th(text[index])).T / .1
            truth = torch.arange(len(index), device="cuda")
            loss = (F.cross_entropy(logits, truth) + F.cross_entropy(logits.T, truth)) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    torch.save(dict(image=ih.state_dict(), text=th.state_dict(), seed=seed), work / f"alignment_{seed}.pt")
    with torch.inference_mode():
        return F.normalize(ih(image)).cpu().numpy(), F.normalize(th(text)).cpu().numpy()


def retrieval(frame, aligned, language, train, role, seed):
    indices = frame.loc[frame.domain_role.eq(role)].drop_duplicates("normalized").index.to_numpy()
    score = aligned[indices] @ language[indices].T
    selected = frame.iloc[indices]
    distinct = ~selected.normalized.isin(frame.normalized.iloc[train]).to_numpy()
    rows = []
    for direction, matrix in (("image_to_text", score), ("text_to_image", score.T)):
        rank = np.argsort(-matrix, axis=1, kind="stable")[:, :10]
        correct = rank == np.arange(len(matrix))[:, None]
        for subset, select in (("all", np.ones(len(score), dtype=bool)), ("novel_caption", distinct)):
            if select.any():
                for threshold in (1, 5, 10):
                    rows.append(dict(role=role, cr_code=selected.linked_CR_code.iloc[0], seed=seed, task=direction,
                                     subset=subset, k=threshold, queries=int(select.sum()),
                                     recall=correct[select, :threshold].any(1).mean()))
    return rows


def probes(frame, features):
    rows, counts, predictions = [], [], []
    for task in ("behavior", "product_class"):
        status = frame[f"linked_{task}"]
        modality = "robot" if task == "behavior" else "product"
        good = status.notna() & frame.linked_modality.eq(modality)
        train = (good & frame.domain_role.eq("train")).to_numpy()
        classes_fit = set(status[train])
        defined = sorted(set(status[good]))
        for method, representation in features.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
            model.fit(representation[train], status[train].to_numpy())
            for role in ("development", "holdout"):
                valid = (good & frame.domain_role.eq(role)).to_numpy()
                actual = status[valid].to_numpy()
                guess = model.predict(representation[valid])
                known = np.isin(actual, list(classes_fit))
                supported = [label for label in defined if label in actual]
                precision, recall, f1, support = precision_recall_fscore_support(actual, guess, labels=supported,
                                                                                zero_division=0)
                common = dict(task=task, method=method, role=role, cr_code=frame.loc[valid, "linked_CR_code"].iloc[0])
                rows.append(dict(**common, train=int(train.sum()), evaluated=int(valid.sum()),
                                 held_labels=len(supported), known_targets=int(known.sum()),
                                 accuracy=accuracy_score(actual, guess), macro_f1=f1.mean(),
                                 weighted_f1=f1_score(actual, guess, labels=supported, average="weighted", zero_division=0),
                                 known_class_macro_f1=f1_score(actual[known], guess[known], labels=sorted(set(actual[known])),
                                                               average="macro", zero_division=0) if known.any() else np.nan))
                counts.extend(dict(**common, label=label, examples=n, precision=p, recall=r, f1=f)
                              for label, n, p, r, f in zip(supported, support, precision, recall, f1))
                predictions.append(frame.loc[valid, ["sample_id", "linked_group_id"]].assign(**common, truth=actual, predicted=guess))
    return pd.DataFrame(rows), pd.DataFrame(counts), pd.concat(predictions, ignore_index=True)


def run(data, output, weights):
    started = perf_counter()
    work = output / "caption_cr_holdout"
    work.mkdir(exist_ok=True)
    selected = choose_rows(linked_captions(output), output)
    selected.drop(columns=["caption", "rgb_archive_member"]).to_parquet(work / "cohort.parquet", index=False)
    image = image_features(data, work, selected, weights)
    train = np.flatnonzero(selected.domain_role.eq("train"))
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, max_features=6000)
    bound = vec.fit_transform(selected.caption.iloc[train])
    svd = TruncatedSVD(128, random_state=42).fit(bound)
    text = svd.transform(vec.transform(selected.caption)).astype(np.float32)
    pca = PCA(64, svd_solver="randomized", random_state=42).fit(image[train])
    joblib.dump((vec, svd, pca), work / "transforms.joblib")
    methods = {"rgb_resnet18_512": image, "rgb_pca_64": pca.transform(image)}
    details = []
    for seed in (42, 43):
        aligned, language = train_alignment(image, text, train, seed, work)
        methods[f"caption_aligned_rgb_{seed}"] = aligned
        for role in ("development", "holdout"):
            details.extend(retrieval(selected, aligned, language, train, role, seed))
    scores, per_class, predictions = probes(selected, methods)
    rng = np.random.default_rng(42)
    paired = []
    for (task, role), section in predictions.groupby(["task", "role"]):
        if task != "behavior":
            continue
        baseline = section.loc[section.method.eq("rgb_resnet18_512")].set_index("linked_group_id")
        labels = sorted(set(baseline.truth))
        choices = rng.integers(len(baseline), size=(3000, len(baseline)))
        weights_by_group = np.stack([np.bincount(ids, minlength=len(baseline)) for ids in choices])

        def boot_f1(group):
            stats = np.column_stack([np.column_stack([(group.truth.eq(label) & group.predicted.eq(label)),
                                      group.truth.eq(label).astype(int) + group.predicted.eq(label).astype(int)])
                                      for label in labels]).astype(float)
            values = weights_by_group @ stats
            return np.divide(2*values[:, ::2], values[:, 1::2], out=np.zeros_like(values[:, ::2]),
                             where=values[:, 1::2]>0).mean(1)

        control = boot_f1(baseline)
        for name in ("rgb_pca_64", "caption_aligned_rgb_42", "caption_aligned_rgb_43"):
            hit = section.loc[section.method.eq(name)].set_index("linked_group_id").loc[baseline.index]
            lo, hi = np.quantile(boot_f1(hit)-control, [.025, .975])
            reporter = scores.loc[scores.task.eq(task) & scores.role.eq(role)].set_index("method").macro_f1
            paired.append(dict(task=task, role=role, method=name, groups=len(hit),
                               improvement=reporter[name]-reporter["rgb_resnet18_512"], ci95_low=lo, ci95_high=hi))
    for name, table in (("probes", scores), ("per_class", per_class), ("retrieval", pd.DataFrame(details)),
                        ("behavior_bootstrap", pd.DataFrame(paired))):
        table.to_csv(work / f"{name}.csv", index=False)
        table.to_parquet(work / f"{name}.parquet", index=False)
    predictions.to_parquet(work / "probe_predictions.parquet", index=False)
    print(scores.to_string(index=False), flush=True)
    print(f"Elapsed {perf_counter()-started:.1f} seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "output", "weights"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
