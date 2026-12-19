import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def place(out, src, dst=None):
    path = out / (dst or src)
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / src, path)


def stage(out):
    out = out.resolve()
    if out == ROOT or ROOT in out.parents or out.exists():
        raise ValueError("Choose an unused directory outside this checkout")
    out.mkdir(parents=True)
    manifest = {n: h for h, n in (s.split("  ", 1) for s in
                (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines())}
    place(out, "dataset/reader.py")
    for split in ("train", "val"):
        place(out, f"dataset/audit/{split}.jsonl")
        for name in ("tasks", "conditions", "states"):
            place(out, f"dataset/{split}/{name}.jsonl")
    scripts = ROOT / "method/ops"
    for p in sorted(scripts.glob("*.py")):
        place(out, p.relative_to(ROOT))
    root = Path("method/vf3/mtrim")
    place(out, "replication/vision/validation-1.json", root / "direct100/validation-1.json")
    place(out, "replication/vision/switch.json", root / "round2/validation-controls/switch.json")
    place(out, root / "round2/vision/val-commands.json")
    for index, view in [(2, "front"), (3, "wrist")]:
        stage_dir = root / f"round{index}"
        place(out, stage_dir / "vision/vocab.json")
        for split, count in (("train", 2000), ("val", 100)):
            place(out, stage_dir / f"vision/{split}-images.json")
            if index == 3:
                place(out, stage_dir / f"{split}-joints.json")
            dest = out / f"method/cache/mtrim{index}-images" / split / "samples"
            dest.mkdir(parents=True)
            remaining = {f"{n:04d}.npz" for n in range(1, count + 1)}
            for package in sorted((HERE / view).glob(f"{split}-*.zip")):
                name = package.relative_to(ROOT).as_posix()
                if sha256(package.read_bytes()).hexdigest() != manifest[name]:
                    raise ValueError(name)
                with zipfile.ZipFile(package) as z:
                    for member in z.infolist():
                        remaining.remove(member.filename)
                        with z.open(member) as f, (dest / member.filename).open("xb") as target:
                            shutil.copyfileobj(f, target)
            if remaining:
                raise ValueError(f"Missing {len(remaining)} samples in {view}/{split}")
    originals = ROOT / "method/real"
    for p in sorted(originals.rglob("*")):
        if p.is_file() and (p.suffix == ".py" or p.name in
                {"plan.md", "vocab19.json", "front19.npz", "wrist19.npz"}
                or (originals / "sources") in p.parents):
            place(out, p.relative_to(ROOT))
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    stage(parser.parse_args().directory)
