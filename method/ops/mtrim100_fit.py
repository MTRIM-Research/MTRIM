from mtrim100_data import ROOT, SPLIT, WORK, sha, raw, read, save, dataset, report
import datetime, os, sys, random, time, math, collections, hashlib
from pathlib import Path

SEQ = ROOT / "rewriter"
SCRIPTS = {
    "common.py": "69536f695cf891d1211ac1f78896f2f49d762b556fe6e2acc51d5a8354a7dc4d",
    "direct_text.py": "1890c6b303b29421568aa7b400ec5597f8f98250b2c50c883079088446344b55",
    "fetch.py": "b84da4b17923a69c2288de8614b21a35fcf1309f8b1330b8f2410e87a3e0630b",
    "train_direct.py": "b8543eaeaca03dfcc4ff44e3744d25ca06811cbc4a8136e54773c485fc4180ab",
}
SEED = 173
BATCH = 24
EPOCHS = 4
LIMIT = 48
EXP = WORK / "direct100"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def previous_code():
    for name, h in SCRIPTS.items():
        assert digest(SEQ / name) == h
    sys.path.insert(0, str(SEQ))
    import direct_text, train_direct, common, fetch

    for m in [direct_text, train_direct, common, fetch]:
        assert Path(m.__file__).resolve().parent == SEQ
    assert fetch.REV == "7ae557604adf67be50417f59c2c2f167def9a775"
    assert fetch.W.name == "Qwen2.5-0.5B-Instruct"
    assert train_direct.RANK == 8 and train_direct.LR == 0.00035
    return (direct_text, train_direct, common)


def code():
    return {k: digest(ROOT / "ops" / k) for k in ["mtrim100_data.py", "mtrim100_fit.py"]}


def restrict(phase):
    reject = [
        ROOT / "records",
        ROOT / "results",
        SPLIT / "test",
        SPLIT / "audit",
        ROOT / "vf3/raw",
        ROOT / "vf3/prompts",
        ROOT / "vf3/work",
        ROOT / "vf3/view",
        ROOT / "vf3/motion-diagnosis",
        ROOT.parent / "results",
        ROOT.parent / "TASKS",
    ]
    if phase not in ("validate",):
        reject.append(SPLIT / "val")
    if phase in ("predict", "validate"):
        reject.append(SPLIT / "train")
    if phase != "predict":
        reject.append(WORK / "inputs")

    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        f = Path(os.path.abspath(os.fsdecode(args[0])))
        if ROOT.parent not in f.parents:
            return
        if any((z == f or z in f.parents for z in reject)):
            raise PermissionError("dataset split outside " + phase)

    sys.addaudithook(guard)


def plan(rec):
    assert rec["examples"] == "ca7fc8dbea5e7c98a95344c780d609fd2fe2c3ac4561ecd1dd3761e760f97eb6"
    rng = random.Random(SEED)
    order = []
    for _ in range(EPOCHS):
        xs = list(range(rec["pairs"]))
        rng.shuffle(xs)
        perm = [i for u in xs for i in (u * 2, u * 2 + 1)]
        assert sorted(perm) == list(range(rec["sequences"]))
        order.append(perm)
    return order


def encode(t, tokenizer, examples):
    data = {}
    for idx, r in enumerate(examples):
        prefix = tokenizer.encode(t.prompt(tokenizer, r["input"]), add_special_tokens=False)
        answer = tokenizer.encode(r["output"], add_special_tokens=False) + [tokenizer.eos_token_id]
        assert tokenizer.decode(answer[:-1]) == r["output"]
        assert len(prefix) + len(answer) < 240 and 1 < len(answer) <= LIMIT
        data[idx] = (prefix, answer)
    return data


def adapter(net, train):
    params = train.inject(net)
    assert len(params) == 192 and sum((p.numel() for p in params.values())) == 1081344
    assert set(params) == {n for (n, p) in net.named_parameters() if p.requires_grad}
    return params


def fit(mode):
    import torch
    from safetensors.torch import save_file

    (direct, train, core) = previous_code()
    cpu = mode == "check"
    smoke = mode == "pilot"
    if not cpu:
        assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
        assert not (EXP / "train.json").exists()
    (tok, net, hw) = core.open_local(device="cpu" if cpu else "cuda")
    torch.manual_seed(SEED)
    frozen = sum((p.numel() for p in net.parameters()))
    assert frozen == 494032768 and (not any((p.requires_grad for p in net.parameters())))
    params = adapter(net, train)
    rows = dataset("train")
    info = report("train")
    data = encode(direct, tok, rows)
    order = plan(info)
    n = sum((math.ceil(len(seq) / BATCH) for seq in order))
    assert n == 1336 and len(data) == 8000
    recipe = dict(
        study="MTRIM-intent2200-direct100",
        model=hw["model"],
        revision=hw["source"],
        frozen=frozen,
        adapter_params=sum((p.numel() for p in params.values())),
        base_tensor="fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        train=info,
        batch=BATCH,
        epochs=EPOCHS,
        steps=n,
        lr=0.00035,
        weight_decay=0.01,
        optimizer="AdamW fused",
        warmup=12,
        seed=SEED,
        order_digest=sha(raw(order)),
        rank=8,
        alpha=16,
        layers=24,
        projection="q k v o",
        loss="answer including EOS only",
        system=direct.SYSTEM,
        limit=LIMIT,
        prior_code=SCRIPTS,
        code=code(),
        selection=["canonical_pair", "variant_pair", "canonical_retain", "all_exact", "earliest"],
        plan_text=digest(WORK / "protocol.md"),
    )
    print(
        "data checked",
        len(rows),
        "examples",
        n,
        "updates",
        hw["model"],
        len(params),
        "tensors",
        hw["device"],
        flush=True,
    )
    if cpu:
        pp = [data[u] for u in (0, 1, 3)]
        (ids, ans) = pp[0]
        with torch.inference_mode():
            z = net.model(input_ids=torch.tensor([ids + ans]), use_cache=False).last_hidden_state
            logits = net.lm_head(z[0, len(ids) - 1 : -1]).float()
            assert (
                logits.shape == (len(ans), net.config.vocab_size) and torch.isfinite(logits).all()
            )
        print(
            "CPU prompt, tokenization and supervised positions checked",
            sha(raw(recipe)),
            flush=True,
        )
        return
    if smoke:
        assert not (EXP / "pilot.json").exists()
    else:
        receipt = read(EXP / "pilot.json")
        assert receipt["recipe"] == sha(raw(recipe)) and receipt["ok"] and (receipt["steps"] == 3)
        assert not (EXP / "recipe.json").exists()
        save(EXP / "recipe.json", recipe)
    start = now()
    opt = torch.optim.AdamW(list(params.values()), lr=0.00035, weight_decay=0.01, fused=True)
    log = []
    ckpts = []
    net.train()
    tic = time.perf_counter()
    for e, perm in enumerate(order, 1):
        losses = []
        for b in range(0, len(perm), BATCH):
            batch = perm[b : b + BATCH]
            step = len(log) + 1
            lr = opt.param_groups[0]["lr"] = train.schedule(step, n)
            opt.zero_grad(set_to_none=True)
            loss = train.do_loss(net, data, batch, tok.pad_token_id)
            loss.backward()
            norm = float(
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
            )
            opt.step()
            losses.append(loss.item())
            assert math.isfinite(losses[-1]) and losses[-1] >= 0.0
            log.append(dict(epoch=e, step=step, count=len(batch), lr=lr, ce=losses[-1], norm=norm))
            if smoke and step == 3:
                assert norm > 0 and any(
                    (
                        p.detach().count_nonzero().item() > 0
                        for (k, p) in params.items()
                        if k.endswith(".B")
                    )
                )
                save(
                    EXP / "pilot.json",
                    dict(
                        recipe=sha(raw(recipe)),
                        start=start,
                        end=now(),
                        steps=3,
                        ok=True,
                        hardware=hw,
                        updates=log,
                    ),
                )
                print("pilot passed; discarding these adapter tensors", flush=True)
                return
            if step % 100 == 0:
                print(
                    "step",
                    step,
                    n,
                    "loss",
                    round(losses[-1], 6),
                    "elapsed",
                    round(time.perf_counter() - tic, 2),
                    flush=True,
                )
        fp = EXP / ("epoch%d.safetensors" % e)
        assert not fp.exists()
        save_file({k: p.detach().cpu() for (k, p) in params.items()}, str(fp))
        ckpts.append(
            dict(
                epoch=e,
                sha=digest(fp),
                step=len(log),
                mean_batch_ce=sum(losses) / len(losses),
                timestamp=now(),
            )
        )
        print("finished epoch", ckpts[-1], flush=True)
    assert len(log) == n and sum((z["count"] for z in log)) == 32000
    save(
        EXP / "train.json",
        dict(
            start=start,
            end=now(),
            recipe=digest(EXP / "recipe.json"),
            seconds=time.perf_counter() - tic,
            peak_allocated=torch.cuda.max_memory_allocated(),
            checkpoints=ckpts,
            updates=log,
            runtime=hw,
        ),
    )
    print("fit complete", digest(EXP / "train.json"), flush=True)


def match(row, label):
    return row["valid"] and row["output"] == label


def score(samples, outputs):
    assert len(samples) == len(outputs) == 400
    vals = {}
    for kind in ("canonical", "variant"):
        ids = [i for (i, u) in enumerate(samples) if u["kind"] == kind]
        assert len(ids) == 200
        pos = [i for i in ids if samples[i]["label"] == "retain"]
        change = [i for i in ids if samples[i]["label"] == "switch"]
        assert len(pos) == len(change) == 100
        for a, b in zip(pos, change, strict=True):
            assert (
                samples[a]["n"] == samples[b]["n"] and samples[a]["output"] != samples[b]["output"]
            )
        vals[kind + "_retain"] = sum((match(outputs[i], samples[i]["output"]) for i in pos))
        vals[kind + "_switch"] = sum((match(outputs[i], samples[i]["output"]) for i in change))
        vals[kind + "_pair"] = sum(
            (
                match(outputs[a], samples[a]["output"]) and match(outputs[b], samples[b]["output"])
                for (a, b) in zip(pos, change, strict=True)
            )
        )
        vals[kind + "_same"] = sum(
            (
                outputs[a]["output"] == outputs[b]["output"]
                for (a, b) in zip(pos, change, strict=True)
            )
        )
    vals["all_exact"] = sum(
        (match(row, x["output"]) for (row, x) in zip(outputs, samples, strict=True))
    )
    vals["invalid"] = sum((not t["valid"] for t in outputs))
    return vals


def best(values):
    assert set(values) == set(range(5))
    return max(
        range(1, 5),
        key=lambda e: (
            values[e]["canonical_pair"],
            values[e]["variant_pair"],
            values[e]["canonical_retain"],
            values[e]["all_exact"],
            -e,
        ),
    )


def predict(direct, core, net, tok, texts):
    assert len(texts) == len(set(texts)) and all(
        (isinstance(t, str) and t.count("\n") == 2 for t in texts)
    )
    prompts = [direct.prompt(tok, x) for x in texts]
    rows = core.generate(tok, net, prompts, LIMIT, batch=24)
    assert len(rows) == len(texts)
    for r, t in zip(rows, texts, strict=True):
        token_ids = r["generated_ids"]
        stopped = tok.eos_token_id in token_ids
        if stopped:
            token_ids = token_ids[: token_ids.index(tok.eos_token_id)]
        output = tok.decode(token_ids, skip_special_tokens=True).strip()
        assert output == r["output"]
        r["input_sha"] = sha(t.encode())
        r["valid"] = bool(
            stopped
            and output.strip()
            and (not any((c in output for c in "\n\r\x00")))
            and ("<|" not in output)
        )
        r["stopped"] = stopped
    return rows


def evaluate(test=False):
    import torch
    from safetensors.torch import load_file

    (direct, train, core) = previous_code()
    meta = read(EXP / "train.json")
    conf = read(EXP / "recipe.json")
    assert (
        meta["recipe"] == digest(EXP / "recipe.json")
        and conf["code"] == code()
        and (conf["prior_code"] == SCRIPTS)
    )
    assert conf["system"] == direct.SYSTEM and conf["plan_text"] == digest(WORK / "protocol.md")
    before = now()
    (tok, net, hw) = core.open_local()
    assert hw["source"] == conf["revision"]
    net.eval()

    def load(p, e):
        f = EXP / ("epoch%d.safetensors" % e)
        assert digest(f) == meta["checkpoints"][e - 1]["sha"]
        v = load_file(str(f))
        assert set(v) == set(p)
        with torch.no_grad():
            for k, w in p.items():
                w.copy_(v[k])
        net.eval().requires_grad_(False)

    if not test:
        assert not (EXP / "selected.json").exists()
        rows = dataset("val")
        assert (
            report("val")["examples"]
            == "b216b032a875156af9c49fc2012a3cd047315067800a6280f633c75d3e572b64"
        )
        metrics = {}
        logs = {}
        texts = [r["input"] for r in rows]
        for e in range(5):
            if e == 1:
                params = adapter(net, train)
            if e:
                load(params, e)
            rec = predict(direct, core, net, tok, texts)
            metrics[e] = score(rows, rec)
            logs[e] = save(EXP / ("validation-%d.json" % e), rec)
            print("validation", e, metrics[e], flush=True)
        i = best(metrics)
        save(
            EXP / "selected.json",
            dict(
                epoch=i,
                train=digest(EXP / "train.json"),
                val=report("val"),
                metrics=metrics,
                files=logs,
                sha=meta["checkpoints"][i - 1]["sha"],
                start=before,
                end=now(),
                hardware=hw,
            ),
        )
        print("selected", i, digest(EXP / "selected.json"), flush=True)
        return
    chosen = read(EXP / "selected.json")
    assert digest(EXP / "selected.json") == os.environ["MTRIM_SEAL"]
    assert (
        chosen["train"] == digest(EXP / "train.json")
        and chosen["sha"] == meta["checkpoints"][chosen["epoch"] - 1]["sha"]
    )
    assert chosen["epoch"] == best({int(k): v for (k, v) in chosen["metrics"].items()})
    assert not (EXP / "heldout.json").exists()
    src = WORK / "inputs/dialogue.json"
    texts = read(src)
    assert digest(src) == os.environ["MTRIM_INPUT"] and len(texts) == 100
    load(adapter(net, train), chosen["epoch"])
    rows = predict(direct, core, net, tok, texts)
    save(
        EXP / "heldout.json",
        dict(
            start=before,
            end=now(),
            model=digest(EXP / "selected.json"),
            inputs=digest(src),
            rows=rows,
            hardware=hw,
        ),
    )
    print(
        "generated",
        len(rows),
        "invalid",
        sum((not v["valid"] for v in rows)),
        digest(EXP / "heldout.json"),
        flush=True,
    )


if __name__ == "__main__":
    phase = sys.argv[1]
    assert __debug__ and phase in ("check", "pilot", "train", "validate", "predict")
    restrict(phase)
    if phase in ("validate", "predict"):
        evaluate(test=phase == "predict")
    else:
        fit(phase)
