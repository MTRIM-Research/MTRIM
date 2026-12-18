from pathlib import Path
from collections import defaultdict, Counter
import csv, json, hashlib, time, os, re, sys, platform

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "results" / "rq3_seq"


def sha(p):
    with open(p, "rb") as f:
        return digest(f)


def sig(s):
    return hashlib.sha256(s.encode()).hexdigest()


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    b = json.dumps(x, sort_keys=True, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    if p.exists():
        assert p.read_text() == b, p.name
        return
    t = p.with_name(p.name + ".writing")
    with t.open("x") as f:
        f.write(b)
    t.rename(p)


def open_local(folder=None, device="cuda"):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TOKENIZERS_PARALLELISM"):
        os.environ[name] = "false" if name == "TOKENIZERS_PARALLELISM" else "1"
    from fetch import W, REV, verify
    import torch, transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM

    torch.manual_seed(173)
    torch.set_num_threads(2)
    verify()
    where = folder or W
    start = time.monotonic()
    tok = AutoTokenizer.from_pretrained(
        where, local_files_only=True, trust_remote_code=False, padding_side="left"
    )
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = (
        AutoModelForCausalLM.from_pretrained(
            where,
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    if device == "cuda":
        torch.cuda.synchronize()
    return (
        tok,
        model,
        dict(
            load_s=round(time.monotonic() - start, 4),
            parameters=sum((p.numel() for p in model.parameters())),
            device=torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
            torch=torch.__version__,
            dtype=str(dtype),
            transformers=transformers.__version__,
            model=W.name,
            source=REV,
            seed=173,
            offline=True,
        ),
    )


def tokenize(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def chat(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def generate(tok, model, prompts, limit, batch=12, forced=None):
    import torch

    out = []
    with torch.inference_mode():
        for off in range(0, len(prompts), batch):
            p = prompts[off : off + batch]
            ts = time.perf_counter()
            enc = tok(p, return_tensors="pt", padding=True, add_special_tokens=False).to(
                model.device
            )
            n = enc.input_ids.size(1)
            if forced:
                ids = [tok.encode(x, add_special_tokens=False) for x in forced]
                assert all((len(i) == 1 for i in ids))
                v = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
                raw = v[:, [a[0] for a in ids]]
                labels = raw.argmax(1).cpu().tolist()
                pred = [forced[j] for j in labels]
                top = tok.batch_decode(v.argmax(1).view(-1, 1))
                scores = raw.cpu().tolist()
                outputs = [[ids[j][0]] for j in labels]
            else:
                xy = model.generate(
                    **enc,
                    do_sample=False,
                    max_new_tokens=limit,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    temperature=None,
                    top_p=None,
                    top_k=None
                )
                outputs = xy[:, n:].cpu().tolist()
                pred = [s.strip() for s in tok.batch_decode(outputs, skip_special_tokens=True)]
                top = [None] * len(p)
                scores = [None] * len(p)
            elapsed = time.perf_counter() - ts
            for i, s in enumerate(pred):
                out.append(
                    dict(
                        prompt_hash=sig(p[i]),
                        output=s,
                        logits=scores[i],
                        unconstrained_first=top[i],
                        input_ids=enc.input_ids[i][enc.attention_mask[i].bool()].cpu().tolist(),
                        generated_ids=outputs[i],
                        batch=off // batch,
                        width=len(p),
                        batch_seconds=elapsed,
                    )
                )
    return out


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()
