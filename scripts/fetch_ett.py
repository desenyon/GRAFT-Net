"""Opt-in, content-verified download. Training itself never fetches files."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from graft_net.data.ett import DIGESTS, SOURCE, verify


def fetch(directory: Path, name: str) -> Path:
    if name not in DIGESTS:
        raise ValueError("Unknown ETT dataset")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.csv"
    if path.exists():
        verify(path, name)
        return path
    url = f"{SOURCE}/{name}.csv"
    with urlopen(url, timeout=60) as response:  # noqa: S310 - fixed HTTPS origin and names
        data = response.read(4_000_000)
    with NamedTemporaryFile(dir=directory, delete=False) as temp:
        staging = Path(temp.name)
        temp.write(data)
    try:
        verify(staging, name)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/data"))
    args = parser.parse_args()
    for dataset in DIGESTS:
        print(fetch(args.directory, dataset))
