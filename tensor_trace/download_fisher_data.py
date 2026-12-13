#!/usr/bin/env python3
"""Cache independent public classification datasets and record content hashes."""
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
URLS = {
    "letter.zip": "https://archive.ics.uci.edu/static/public/59/letter+recognition.zip",
    "bean.zip": "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip",
    "vehicle.zip": "https://archive.ics.uci.edu/static/public/149/statlog+vehicle+silhouettes.zip",
}


def main():
    DATA.mkdir(exist_ok=True)
    old_path = DATA / "manifest.json"
    old = json.loads(old_path.read_text()) if old_path.exists() else {}
    manifest = {}
    for name, url in URLS.items():
        path = DATA / name
        if not path.exists():
            print(f"Downloading {url}", flush=True)
            with urllib.request.urlopen(url, timeout=90) as response:
                raw = response.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"Corrupt archive from {url}")
            temp = path.with_suffix(".tmp")
            temp.write_bytes(raw)
            temp.replace(path)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if name in old and old[name]["sha256"] != digest:
            raise ValueError(f"Cached data checksum changed: {path}")
        manifest[name] = {"url": url, "sha256": digest, "bytes": len(raw)}
        print(name, digest, len(raw), flush=True)
    old_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
