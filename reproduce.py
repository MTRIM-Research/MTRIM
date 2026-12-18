import argparse
import csv
import hashlib
import io
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))


def verify_tree():
    seen = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if name in seen or path.is_symlink() or ROOT not in path.resolve().parents:
            raise ValueError(f"Invalid manifest entry {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
        seen.add(name)
    print(f"Verified {len(seen):,} release files.", flush=True)


def render(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".6f") if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue().encode("utf-8")


def analyze():
    import cases
    import simulation
    import pointing

    subprocess.run([sys.executable, "-B", str(cases.DATA / "verify.py")], check=True)
    items = cases.check_inputs()
    attempts = cases.add_retries(items)
    print(f"Matched {len(items):,} model/task/start keys, {sum(attempts.values()):,} extra runs.")
    tables = simulation.analyze(items)
    tables["rq2_language"] = cases.language()
    tables.update(pointing.analyze())
    for name, rows in sorted(tables.items()):
        rq, table = name.split("_", 1)
        yield Path(rq.upper()) / (table + ".csv"), render(rows)


def main():
    if not __debug__:
        raise SystemExit("Assertions are required. Run without -O or PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description="Check all four results from recorded trials.")
    parser.add_argument("--out", type=Path, help="Also save recomputed tables in a new directory")
    options = parser.parse_args()
    verify_tree()
    generated = dict(analyze())
    actual = {p.relative_to(ROOT / "results") for p in (ROOT / "results").glob("RQ*/*.csv")}
    if set(generated) != actual:
        raise ValueError(f"Unexpected table set: {set(generated) ^ actual}")
    if options.out:
        options.out.mkdir(parents=True, exist_ok=False)
    for relative, payload in generated.items():
        if options.out:
            out = options.out / relative
            out.parent.mkdir(exist_ok=True)
            with out.open("xb") as f:
                f.write(payload)
        if (ROOT / "results" / relative).read_bytes() != payload:
            raise ValueError(f"Recomputed values differ in {relative}")
        print(f"OK {relative}")
    print(f"All {len(generated)} tables match the release.")


if __name__ == "__main__":
    main()
