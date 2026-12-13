import argparse
import gc
import json
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import ART
from .features import ALL, BLOCKS
from .metrics import ranking_metrics


def read_split(manifest, days, columns, for_fit=False):
    shards = [s for s in manifest["shards"] if s["day"] in days]
    if not shards:
        raise ValueError(f"Missing days {days}")
    indices = [ALL.index(c) for c in columns]
    features, labels, group_sizes = [], [], []
    for shard in shards:
        with np.load(shard["path"]) as part:
            y, groups = part["y"], part["groups"]
            matrix = part["x"][:, indices]
            if for_fit:
                # A constant-label group supplies no preference pair to LambdaRank.
                starts = np.cumsum(groups) - groups
                informative = np.maximum.reduceat(y, starts) > np.minimum.reduceat(y, starts)
                keep = np.repeat(informative, groups)
                matrix, y, groups = matrix[keep], y[keep], groups[informative]
            features.append(matrix)
            labels.append(y)
            group_sizes.append(groups)
    return np.concatenate(features), np.concatenate(labels), np.concatenate(group_sizes)


def fit(manifest, days, columns, rounds, threads):
    x, y, groups = read_split(manifest, days, columns, for_fit=True)
    model = lgb.LGBMRanker(objective="lambdarank", label_gain=[0, 1, 2, 3],
                           lambdarank_truncation_level=13, n_estimators=rounds, learning_rate=0.05,
                           num_leaves=31, min_child_samples=120, max_bin=127, random_state=42,
                           deterministic=True, force_col_wise=True, n_jobs=threads, verbosity=-1)
    categorical = [columns.index(c) for c in ["category", "location_id"]]
    model.fit(x, y, group=groups, categorical_feature=categorical, feature_name=columns)
    return model.booster_


def train(threads):
    manifest = json.loads((ART / "manifest.json").read_text())
    records = []
    def evaluate(stage, day, block, rounds, labels, scores, groups):
        row = dict(stage=stage, valid_day=day, block=block, rounds=rounds,
                   **ranking_metrics(labels, scores, groups))
        records.append(row)
        print(row, flush=True)

    def evaluate_baseline(day, stage):
        x, y, groups = read_split(manifest, [day], ["pctr"])
        evaluate(stage, day, "pctr", 0, y, x[:, 0], groups)

    evaluate_baseline(3, "development")
    for block, columns in BLOCKS.items():
        model = fit(manifest, [0, 1], columns, 80, threads)
        x, y, groups = read_split(manifest, [3], columns)
        for rounds in [30, 80]:
            scores = model.predict(x, num_iteration=rounds, num_threads=threads)
            evaluate("development", 3, block, rounds, y, scores, groups)
        del x, model
        gc.collect()
    best = max(records, key=lambda row: row["ndcg10"])
    block, rounds = best["block"], best["rounds"]
    evaluate_baseline(4, "holdout")
    bundle = Path(tempfile.mkdtemp(prefix="model-", dir=ART))
    if block != "pctr":
        columns = BLOCKS[block]
        model = fit(manifest, [0, 1, 2], columns, rounds, threads)
        x, y, groups = read_split(manifest, [4], columns)
        evaluate("holdout", 4, block, rounds, y, model.predict(x, num_threads=threads), groups)
        del x, model
        model = fit(manifest, list(range(5)), columns, rounds, threads)
        model.save_model(str(bundle / "ranker.txt"))
        if block == "text":
            shutil.copyfile(manifest["idf"], bundle / "idf.npy")
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(reports / "experiments.csv", index=False)
    tmp = bundle / "model.json"
    tmp.write_text(json.dumps(dict(block=block, rounds=rounds, directory=bundle.as_posix())))
    tmp.replace(ART / "model.json")
    print(f"Selected {block}, {rounds} iterations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    start = perf_counter()
    train(args.threads)
    print(f"Training and evaluation: {perf_counter() - start:.1f}s")
