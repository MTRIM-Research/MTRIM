import argparse
import json
from pathlib import Path

from replication.environments.assets import MODELS, verify


def link(dest, source):
    if not source.exists():
        raise FileNotFoundError(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def prepare(name, weights, target):
    sets = {
        "jepa": ["jepa", "jepa-vlm", "jepa-video"],
        "pi0fast": ["pi-fasttok"],
        "g05": ["g05"],
    }
    for key in sets[name]:
        verify(key, weights / key)
    target.mkdir(parents=True, exist_ok=False)
    if name == "pi0fast":
        spec = MODELS["pi-fasttok"]
        cache = target / "hub" / ("models--" + spec["repo"].replace("/", "--"))
        link(cache / "snapshots" / spec["rev"], weights / "pi-fasttok")
        (cache / "refs").mkdir()
        (cache / "refs/main").write_text(spec["rev"], encoding="ascii")
    elif name == "jepa":
        import yaml

        folder = weights / "jepa/LIBERO"
        for rel in ("dataset_statistics.json", "checkpoints/VLA-JEPA-LIBERO.pt"):
            link(target / "LIBERO" / rel, folder / rel)
        for ext in ("json", "yaml"):
            file = "config." + ext
            raw = (folder / file).read_text(encoding="utf-8")
            load = json.loads if ext == "json" else yaml.safe_load
            cfg = load(raw)
            for sub, field, key in [("qwenvl", "base_vlm", "jepa-vlm"),
                                    ("vj2_model", "base_encoder", "jepa-video")]:
                old = cfg["framework"][sub][field]
                new = str((weights / key).resolve())
                if raw.count(old) != 1:
                    raise ValueError(field)
                raw = raw.replace(old, new)
                cfg["framework"][sub][field] = new
            if load(raw) != cfg:
                raise ValueError("Unexpected config edit")
            (target / "LIBERO" / file).write_text(raw, encoding="utf-8")
    else:
        src = weights / "g05"
        base = target / "checkpoints"
        suite = base / "g05-libero"
        for rel in (".hydra", "model.pt", "dataset_stats.json"):
            link(suite / rel, src / "g05-libero" / rel)
        for where in (base, suite):
            link(where / "action_tokenizer.pt", src / "action_tokenizer.pt")
        processor = src / "qwen3_5_2b_base_processor"
        link(suite / "hf_processor", processor)
        link(base / processor.name, processor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["jepa", "pi0fast", "g05"])
    parser.add_argument("weights", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.name, args.weights.resolve(), args.destination.resolve())
