import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from .data import ART, RAW, unpack, validate
from .features import prepare
from .predict import predict
from .train import train


def pack(source, destination):
    subprocess.run([sys.executable, "tools/pack_submission.py", str(source),
                    "--candidates", str(RAW / "test.csv.gz"), "--output", str(destination)],
                   check=True)


def pack_checked():
    with tempfile.TemporaryDirectory(dir=ART) as tmp:
        sample = Path(tmp) / "sample.txt"
        pack(RAW / "sample_submission.csv", sample)
        reference = RAW / "packed_sample_submission.csv"
        if sample.read_text("ascii") != reference.read_text("ascii"):
            raise ValueError("Packed sample differs from the reference")
        output = Path(tmp) / "submission-top10.txt"
        pack(ART / "submission.csv", output)
        output.replace(ART / "submission-top10.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, help="Official dataset zip; omit if already unpacked")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.archive:
        unpack(args.archive)
    validate()
    prepare()
    train(args.threads)
    predict()
    pack_checked()
