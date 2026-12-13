#!/usr/bin/env python3
"""Cache two additional independent UCI sources for final replication."""
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "final"
URLS = {
    "steel.zip": "https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip",
    "landsat.zip": "https://archive.ics.uci.edu/static/public/146/statlog+landsat+satellite.zip",
}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    manifest = {}
    for name, url in URLS.items():
        file = DATA / name
        if not file.exists():
            print("Downloading", url, flush=True)
            with urllib.request.urlopen(url, timeout=90) as stream:
                blob = stream.read()
            with zipfile.ZipFile(io.BytesIO(blob)) as data:
                if data.testzip() is not None:
                    raise ValueError(f"Corrupt archive: {url}")
            temp = file.with_suffix(".tmp")
            temp.write_bytes(blob)
            temp.replace(file)
        blob = file.read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        if name in old and old[name]["sha256"] != digest:
            raise ValueError(f"Hash mismatch: {file}")
        manifest[name] = {"url": url, "sha256": digest, "bytes": len(blob)}
        print(name, digest, len(blob), flush=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
