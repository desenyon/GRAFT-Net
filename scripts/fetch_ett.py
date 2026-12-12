"""Opt-in, content-verified download. Training itself never fetches files."""

import argparse
from pathlib import Path

from graft_net.data.download import download
from graft_net.data.ett import DIGESTS, SOURCE


def fetch(directory: Path, name: str) -> Path:
    if name not in DIGESTS:
        raise ValueError("Unknown ETT dataset")
    return download(directory, f"{name}.csv", f"{SOURCE}/{name}.csv", DIGESTS[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/data"))
    args = parser.parse_args()
    for dataset in DIGESTS:
        print(fetch(args.directory, dataset))
