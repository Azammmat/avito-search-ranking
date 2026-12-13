import argparse
import shutil
import zipfile
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
ART = Path("artifacts")
KEYS = ["search_id", "item_id"]
BASE = ["pctr", "price", "item_age_days", "category", "location_id"]
HISTORY = ["user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
           "user_logcat_views_7d", "user_item_hours_since_view", "user_logcat_view_share_7d",
           "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
           "price_vs_user_logcat_median_7d"]
FIELDS = KEYS + ["day", "query", "title"] + BASE + HISTORY


def unpack(archive):
    files = {name: RAW / name for name in ["train.csv.gz", "test.csv.gz", "sample_submission.csv",
                                            "packed_sample_submission.csv", "README.md"]}
    with zipfile.ZipFile(archive) as source:
        members = {Path(name).name: name for name in source.namelist()}
        for name, destination in files.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(members[name]) as reader, destination.with_suffix(".part").open("wb") as writer:
                shutil.copyfileobj(reader, writer)
            destination.with_suffix(".part").replace(destination)


def batches(split, chunk_size=40000):
    # The official files are grouped by search. Keep the last group for the next chunk.
    columns = FIELDS + (["target"] if split == "train" else [])
    types = {name: "float32" for name in BASE + HISTORY}
    types.update({name: "str" for name in KEYS + ["query", "title"]})
    pending = None
    seen = set()
    def checked(frame):
        if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
            raise ValueError("Missing or duplicate keys")
        ids = set(frame.search_id)
        if ids & seen or frame.groupby("search_id").day.nunique().ne(1).any():
            raise ValueError("Split search group or inconsistent day")
        seen.update(ids)
        if split == "train" and not frame.target.isin([0, 1, 3]).all():
            raise ValueError("Invalid target")
        return frame.sort_values(KEYS, ignore_index=True)

    for frame in pd.read_csv(RAW / f"{split}.csv.gz", usecols=columns, dtype=types, chunksize=chunk_size):
        if pending is not None:
            frame = pd.concat([pending, frame], ignore_index=True)
        last = frame.search_id.eq(frame.search_id.iloc[-1])
        pending = frame.loc[last]
        if not last.all():
            yield checked(frame.loc[~last])
    if pending is not None:
        yield checked(pending)


def validate():
    template = pd.read_csv(RAW / "sample_submission.csv", dtype={key: str for key in KEYS})
    test = pd.read_csv(RAW / "test.csv.gz", usecols=KEYS, dtype=str)
    if list(template.columns) != KEYS + ["score"] or test.empty:
        raise ValueError("Invalid schema")
    if test.isna().any().any() or template[KEYS].isna().any().any():
        raise ValueError("Missing identifiers")
    keys = test.merge(template[KEYS], on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not keys["_merge"].eq("both").all():
        raise ValueError("Test and sample keys differ")
    for split in ["train", "test"]:
        columns = pd.read_csv(RAW / f"{split}.csv.gz", nrows=0).columns
        if set(columns) != set(FIELDS + (["target"] if split == "train" else [])):
            raise ValueError(f"Unexpected {split} schema")
    print(f"Validated {len(test):,} test pairs and both schemas")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.archive:
        unpack(args.archive)
    validate()
