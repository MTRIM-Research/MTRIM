import argparse
import json
from pathlib import Path


def create(source, target, installed):
    suite = (source / "libero/libero").resolve(strict=True)
    root = suite if installed is None else (installed / "libero").resolve(strict=True)
    paths = dict(benchmark_root=root, bddl_files=root / "bddl_files", init_states=root / "init_files",
                 datasets=root.parent / "datasets", assets=suite / "assets")
    for key, directory in paths.items():
        if key != "datasets" and not directory.is_dir():
            raise FileNotFoundError(directory)
    if not any(paths["assets"].rglob("*.xml")):
        raise ValueError("Install the LIBERO assets before writing a configuration")
    target.mkdir(parents=True, exist_ok=False)
    with (target / "config.yaml").open("x", encoding="utf-8") as out:
        json.dump(paths, out, indent=2, default=str)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("libero_checkout", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--installed-libero", type=Path)
    args = parser.parse_args()
    create(args.libero_checkout, args.destination, args.installed_libero)
