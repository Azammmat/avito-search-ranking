import json
import re
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from .data import ART, BASE, HISTORY, batches

RELATIVE = ["search_size", "pctr_percentile", "pctr_gap", "price_percentile", "age_percentile"]
TEXT = ["query_token_coverage", "token_jaccard", "digit_coverage", "char_tfidf"]
BLOCKS = {"base": BASE, "relative": BASE + RELATIVE, "history": BASE + RELATIVE + HISTORY,
          "text": BASE + RELATIVE + HISTORY + TEXT}
ALL = BLOCKS["text"]
HASH = HashingVectorizer(analyzer="char", ngram_range=(3, 3), n_features=2**17,
                         norm=None, alternate_sign=False, dtype=np.float32)


@lru_cache(maxsize=32000)
def tokens(text):
    return frozenset(re.findall(r"[^\W_]+", text))


def clean(series):
    return series.fillna("").str.lower().str.replace("ё", "е", regex=False).str.replace(
        "[скрыто]", " ", regex=False).str.strip()


def fit_idf():
    # Fixed corpus from the earliest training day, available in every temporal split.
    samples = []
    remaining = 30000
    for frame in batches("train"):
        titles = clean(frame.loc[frame.day.eq(0), "title"]).iloc[:remaining]
        samples.extend(titles)
        remaining -= len(titles)
        if remaining == 0:
            break
    if not samples:
        raise ValueError("Missing day 0 for fitting IDF")
    frequency = HASH.transform(samples).getnnz(axis=0)
    return (1 + np.log((1 + len(samples)) / (1 + frequency))).astype("float32")


def text_features(frame, idf):
    query, title = clean(frame["query"]), clean(frame["title"])
    qcodes, queries = pd.factorize(query)
    tcodes, titles = pd.factorize(title)
    def vectors(texts):
        return normalize(HASH.transform(texts).multiply(idf).tocsr())
    qvec = vectors(queries)[qcodes]
    tvec = vectors(titles)[tcodes]
    cosine = np.asarray(qvec.multiply(tvec).sum(axis=1)).ravel()
    result = np.zeros((len(frame), 4), dtype="float32")
    qsets = [tokens(s) for s in queries]
    tsets = [tokens(s) for s in titles]
    digits = [{v for v in values if any(c.isdigit() for c in v)} for values in qsets]
    for i, (q, t) in enumerate(zip(qcodes, tcodes)):
        a, b = qsets[q], tsets[t]
        overlap = len(a & b)
        result[i, :3] = (overlap / max(len(a), 1), overlap / max(len(a) + len(b) - overlap, 1),
                         len(digits[q] & b) / len(digits[q]) if digits[q] else np.nan)
    result[:, 3] = cosine
    return result


def features(frame, columns, idf=None):
    output = frame[[c for c in BASE + HISTORY if c in columns]].copy()
    if "search_size" in columns:
        group = frame.groupby("search_id", sort=False)
        output["search_size"] = group.item_id.transform("size")
        for name, column in [("pctr_percentile", "pctr"), ("price_percentile", "price"),
                             ("age_percentile", "item_age_days")]:
            output[name] = group[column].rank(pct=True)
        output["pctr_gap"] = group.pctr.transform("max") - frame.pctr
    if "char_tfidf" in columns:
        output[TEXT] = text_features(frame, idf)
    return output[columns].to_numpy(dtype="float32")


def prepare():
    ART.mkdir(exist_ok=True)
    # Publish the new manifest only after every shard is complete.
    directory = Path(tempfile.mkdtemp(prefix="features-", dir=ART))
    idf = fit_idf()
    np.save(directory / "idf.npy", idf)
    shards = []
    for i, frame in enumerate(batches("train")):
        matrix = features(frame, ALL, idf)
        for day, part in frame.groupby("day"):
            path = directory / f"{i}-{day}.npz"
            groups = part.groupby("search_id", sort=False).size().to_numpy()
            np.savez(path, x=matrix[part.index], y=part.target.to_numpy("uint8"), groups=groups)
            shards.append(dict(day=int(day), path=str(path), rows=len(part)))
        if i % 20 == 0:
            print(f"Prepared batch {i + 1}", flush=True)
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps(dict(shards=shards, idf=str(directory / "idf.npy"))))
    manifest.replace(ART / "manifest.json")


if __name__ == "__main__":
    prepare()
