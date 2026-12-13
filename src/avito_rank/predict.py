import json
import tempfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import ART, KEYS, RAW, batches
from .features import BLOCKS, features


def align(template, predictions):
    if list(template.columns) != KEYS + ["score"] or list(predictions.columns) != KEYS + ["score"]:
        raise ValueError("Wrong columns")
    if len(template) != len(predictions) or template[KEYS].isna().any().any():
        raise ValueError("Invalid keys or number of rows")
    result = template[KEYS].merge(predictions, on=KEYS, how="left", validate="one_to_one", sort=False)
    if not np.isfinite(result.score).all():
        raise ValueError("Missing, infinite or unmatched scores")
    return result


def predict():
    config = json.loads((ART / "model.json").read_text())
    block = config["block"]
    directory = Path(config["directory"])
    model = lgb.Booster(model_file=str(directory / "ranker.txt")) if block != "pctr" else None
    idf = np.load(directory / "idf.npy") if block == "text" else None
    pieces = []
    for frame in batches("test"):
        scores = frame.pctr if model is None else model.predict(
            features(frame, BLOCKS[block], idf), num_threads=4)
        pieces.append(frame[KEYS].assign(score=scores))
    template = pd.read_csv(RAW / "sample_submission.csv", dtype={key: str for key in KEYS})
    result = align(template, pd.concat(pieces, ignore_index=True))
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=ART,
                                     suffix=".csv", delete=False) as output:
        result.to_csv(output, index=False)
    Path(output.name).replace(ART / "submission.csv")
    print(f"Saved {len(result):,} predictions")


if __name__ == "__main__":
    predict()
