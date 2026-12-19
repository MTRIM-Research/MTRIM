import argparse
import json
from pathlib import Path

HOST = "127.0.0.1"
RUNS = Path(__file__).resolve().parents[1] / "runs"


def openpi_service(args):
    import jax
    import numpy as np
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    config = {"pi05": "pi05_libero", "pi0fast": "pi0_fast_libero"}[args.model]
    policy = create_trained_policy(get_config(config), args.checkpoint)
    assert jax.default_backend() == "gpu"
    protocols = json.loads((RUNS / "protocols.json").read_bytes())
    run, = [name for name, row in protocols.items()
            if row["model"] == args.model and row["method"] == "full"]
    items = (RUNS / run / "episode-keys.jsonl").read_text().splitlines()
    keys = {r["index"]: r["key"] for r in map(json.loads, items)}
    assert len(items) == 300 and set(keys) == set(range(300))
    infer = policy.infer

    def paired(observation):
        index = int(observation.pop("trial_index"))
        chunk = int(observation.pop("trial_chunk"))
        if chunk == 0 and index != -1:
            data = np.asarray(keys[index], dtype=np.uint32)
            policy._rng = jax.random.wrap_key_data(jax.device_put(data, jax.devices("gpu")[0]))
        return infer(observation)

    policy.infer = paired
    WebsocketPolicyServer(policy, host=HOST, port=args.port, metadata=policy.metadata).serve_forever()


def jepa_service(args):
    import torch
    from deployment.model_server import server_policy as api

    torch.manual_seed(171217)
    model = api.baseframework.from_pretrained(str(args.checkpoint)).to(torch.bfloat16).to(torch.device("cuda:0")).eval()
    api.WebsocketPolicyServer(policy=model, host=HOST, port=args.port, metadata={"env": "simpler_env"}).serve_forever()


def dm_service(args):
    from unittest.mock import patch

    import flask
    import tyro
    from playground.dm05_libero import DM05Exp

    exp = tyro.cli(DM05Exp, args=[
        "--model-config.vision-attn-implementation", "sdpa", "--task", "inference",
        "--model-config.model-name-or-path", str(args.checkpoint), "--model-config.chunk-size", "10",
        "--inference-config.output-action-dim", "7", "--inference-config.image-prompts", "Head", "Left wrist",
        "--inference-config.port", str(args.port)])
    run = flask.Flask.run

    def local(app, *pos, **kwargs):
        if pos or kwargs["port"] != args.port or kwargs.get("debug"):
            raise ValueError("Unexpected server settings")
        return run(app, **dict(kwargs, host=HOST))

    with patch.object(flask.Flask, "run", local):
        exp.inference()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    services = {"pi05": openpi_service, "pi0fast": openpi_service, "jepa": jepa_service, "dm05": dm_service}
    parser.add_argument("--model", choices=sorted(services), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", default=8000, type=int)
    opts = parser.parse_args()
    opts.checkpoint = opts.checkpoint.absolute()
    if not opts.checkpoint.exists():
        raise FileNotFoundError(opts.checkpoint)
    if not __debug__ or not 0 < opts.port < 65536:
        parser.error("Keep assertions enabled and specify a valid port")
    services[opts.model](opts)
