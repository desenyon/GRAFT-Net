"""Download the pinned sensor and social graph benchmarks on request."""

import argparse
from pathlib import Path

from graft_net.data.classification import FILES
from graft_net.data.download import download

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/data"))
    args = parser.parse_args()
    for name, (url, digest) in FILES.items():
        print(download(args.directory, name, url, digest))
