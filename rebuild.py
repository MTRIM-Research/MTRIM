from pathlib import Path
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent / "method"
DATA = ROOT.parent / "dataset"
SRC = ROOT / "ops" / "data2200"
sys.path[:0] = [str(SRC), str(ROOT / "ops")]
import design
import pack


def reconstruct(location):
    for name in ("direct_inputs.py", "items100_sim.py"):
        design.exact(location / "ops" / name, (ROOT / "ops" / name).read_bytes())
    for mod in (design, pack):
        mod.ROOT = location
        mod.WORK = location / "cache" / "intent2200v2"
        mod.TEST = DATA / "test"
    items = design.plan()
    design.save(design.WORK / "plan.json", dict(source=design.TEST_HASH, candidates=items))
    assert design.digest(design.WORK / "plan.json") == pack.PLAN
    with zipfile.ZipFile(ROOT / "construction" / "physics.zip") as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        for name in archive.namelist():
            p = Path(name)
            assert not p.is_absolute() and ".." not in p.parts and p.suffix == ".json"
            design.exact(location / "cache" / p, archive.read(name))
    assert len(list((design.WORK / "checks").glob("*.json"))) == len(items)
    out = location / "generated"
    pack.make(out)
    for p in DATA.rglob("*"):
        if p.is_file() and p.suffix != ".pyc" and p.name != ".DS_Store":
            copy = out / p.relative_to(DATA)
            assert copy.read_bytes() == p.read_bytes(), p
    print("Reconstruction matches the release. Candidate scenarios:", len(items))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not disable assertions.")
    with tempfile.TemporaryDirectory(prefix="intent-rebuild-") as temporary:
        reconstruct(Path(temporary))
