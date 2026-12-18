from pathlib import Path
import hashlib, subprocess, concurrent.futures, json, time

BASE = Path(__file__).resolve().parents[1]
NAME = "Qwen2.5-0.5B-Instruct"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"
W = BASE / "weights" / NAME
FILES = {
    "LICENSE": (11343, "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
    "config.json": (659, "0dbb161213629a23f0fc00ef286e6b1e366d180f"),
    "generation_config.json": (242, "dfc11073787daf1b0f9c0f1499487ab5f4c93738"),
    "merges.txt": (1671839, "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0"),
    "model.safetensors": (
        988097824,
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    ),
    "tokenizer.json": (7031645, "443909a61d429dff23010e5bddd28ff530edda00"),
    "tokenizer_config.json": (7305, "07bfe0640cb5a0037f9322287fbfc682806cf672"),
    "vocab.json": (2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
}


def good(p, entry):
    (n, h) = entry
    if not p.is_file() or p.stat().st_size != n:
        return False
    with p.open("rb") as f:
        if len(h) == 64:
            val = digest(f)
        else:
            val = hashlib.sha1(b"blob " + str(n).encode() + b"\x00" + f.read()).hexdigest()
    return h == val


def verify():
    assert all((good(W / k, v) for (k, v) in FILES.items()))


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()
