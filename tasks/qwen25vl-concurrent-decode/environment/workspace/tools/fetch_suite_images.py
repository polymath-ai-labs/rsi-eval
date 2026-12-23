import argparse
import hashlib
import json
import tempfile
import urllib.request
import zipfile
from pathlib import Path

COCO_VAL2017_URL = "http://images.cocodataset.org/zips/val2017.zip"


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="image_manifest.sha256.json")
    parser.add_argument("--out-dir", required=True, help="directory the manifest's paths are relative to")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    if not manifest:
        raise SystemExit("empty manifest; nothing to fetch")

    out_dir = Path(args.out_dir)
    needed = {Path(rel).name: rel for rel in manifest}

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "val2017.zip"
        print(f"downloading {COCO_VAL2017_URL} ...", flush=True)
        urllib.request.urlretrieve(COCO_VAL2017_URL, zip_path)

        with zipfile.ZipFile(zip_path) as zf:
            members = {Path(n).name: n for n in zf.namelist()}
            missing = set(needed) - set(members)
            if missing:
                raise SystemExit(f"COCO val2017.zip is missing {len(missing)} referenced "
                                 f"image(s), e.g. {sorted(missing)[:5]}")
            for filename, rel in needed.items():
                dest = out_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(members[filename]) as src, open(dest, "wb") as out:
                    out.write(src.read())
                actual, expected = sha256_of(dest), manifest[rel]
                if actual != expected:
                    raise SystemExit(f"checksum mismatch for {rel}: expected {expected}, got {actual}")
    print(f"fetched and verified {len(needed)} images into {out_dir}")


if __name__ == "__main__":
    main()
