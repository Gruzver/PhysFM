"""python scripts/fetch_corpus.py [--out corpus/raw]: download the two FactoryNet simulation shards at the pinned revision
and check their sha256. Sources marked "required": false in corpus/MANIFEST.json were not used in training and are
not downloaded."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "corpus" / "raw")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for src in json.loads((ROOT / "corpus" / "MANIFEST.json").read_text())["sources"]:
        if not src.get("required", True):
            continue
        for name, info in src.get("files", {}).items():
            target = a.out / name
            if not target.exists():
                print("downloading", name)
                urllib.request.urlretrieve(info["url"], target)
            h = hashlib.sha256()
            with open(target, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            if h.hexdigest() != info["sha256"]:
                raise SystemExit(f"{name}: sha256 differs from the manifest")
            print("ok", name)


if __name__ == "__main__":
    main()
