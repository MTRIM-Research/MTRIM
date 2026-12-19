import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent


def constraints(family, group):
    inventory = json.loads((HERE / (family + ".json")).read_bytes())
    if group not in inventory:
        raise ValueError("Choose one of " + ", ".join(sorted(inventory)))
    profile = inventory[group]
    print("Recorded Python", profile["python"], file=sys.stderr)
    entries = {}
    for name, version in profile["packages"].items():
        if name.endswith("_loaded"):
            continue
        key = re.sub(r"[-_.]+", "-", name.lower())
        if not re.fullmatch("[a-z0-9][a-z0-9-]*", key) or not re.fullmatch("[a-zA-Z0-9.+!-]+", version):
            raise ValueError(name)
        if key in entries and entries[key] != version:
            raise ValueError(key)
        entries[key] = version
    return [key + "==" + entries[key] for key in sorted(entries)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family", choices=["simulation", "real"])
    p.add_argument("group")
    args = p.parse_args()
    for item in constraints(args.family, args.group):
        print(item)
