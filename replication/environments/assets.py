import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.parse import quote, urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "weights.json").read_bytes())


def checked_path(folder, entry):
    root = folder.resolve()
    path = (root / entry["path"]).resolve()
    if root not in path.parents:
        raise ValueError("File outside the model directory")
    return path


def verify_file(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Wrong size or missing file: {path.name}")
    digest = hashlib.sha256()
    expected = entry["sha256"]
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"File differs from the pinned revision: {path.name}")


def verify(name, folder):
    for entry in MODELS[name]["files"]:
        verify_file(checked_path(folder, entry), entry)


def fetch(name, folder):
    spec = MODELS[name]
    folder.mkdir(parents=True, exist_ok=True)
    if "repo" in spec:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=spec["repo"], revision=spec["rev"], local_dir=folder,
                          allow_patterns=[x["path"] for x in spec["files"]])
    else:
        for entry in spec["files"]:
            path = checked_path(folder, entry)
            if path.exists():
                verify_file(path, entry)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            url = ("https://storage.googleapis.com/" + spec["bucket"] + "/"
                   + quote(spec["prefix"] + entry.get("object", entry["path"])) + "?"
                   + urlencode({"generation": entry["generation"]}))
            tmp = path.with_name(path.name + ".part")
            with urlopen(url, timeout=180) as src, tmp.open("xb") as dst:
                shutil.copyfileobj(src, dst, 2**20)
            verify_file(tmp, entry)
            tmp.rename(path)
    verify(name, folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fetch", "verify"])
    p.add_argument("name", choices=sorted(MODELS))
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    (fetch if args.action == "fetch" else verify)(args.name, args.directory)
    print(args.name, len(MODELS[args.name]["files"]), "files verified")
