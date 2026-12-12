"""Opt-in, content-verified download. Training itself never fetches files."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def verify_digest(path: Path, digest: str, script: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python scripts/{script} first.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")


def download(directory: Path, name: str, url: str, digest: str) -> Path:
    if not url.startswith("https://") or Path(name).name != name:
        raise ValueError("Expected HTTPS and a single filename")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if path.exists():
        verify_digest(path, digest, "fetch_ett.py or fetch_classification.py")
        return path
    with urlopen(url, timeout=60) as response:  # noqa: S310 - fixed HTTPS origin and names
        data = response.read(48_000_000)
    with NamedTemporaryFile(dir=directory, delete=False) as temp:
        staging = Path(temp.name)
        temp.write(data)
    try:
        verify_digest(staging, digest, "fetch_classification.py")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path
