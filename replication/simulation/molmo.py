import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.envs import libero as lb
from lerobot.scripts import lerobot_eval as ev

from replication.simulation.capture import Capture
from replication.simulation.inputs import cases, options, task_object


def episode(cfg, parts, case):
    seed = case["seed"]
    ev.set_seed(seed)
    task = task_object(case)
    spec = cfg.env
    with tempfile.TemporaryDirectory() as folder:
        state = Path(folder) / "init.pt"
        torch.save(np.asarray([case["initial"]], dtype=np.float64), state)
        task.init_states_file = str(state)
        suite = SimpleNamespace(tasks=[task], get_task=lambda k: [task][k])
        fns = lb._make_env_fns(suite=suite, episode_length=case["horizon"], suite_name=spec.task,
                                task_id=0, n_envs=1, camera_names=lb._parse_camera_names(spec.camera_name),
                                init_states=spec.init_states, gym_kwargs=spec.gym_kwargs, control_mode=spec.control_mode)
        env = lb.gym.vector.SyncVectorEnv(fns)
        try:
            sim = env.envs[0].unwrapped
            assert sim.task_description == task.language and sim.task == task.name
            assert sim.control_mode == "relative" and sim.init_states and sim.init_state_id == 0
            assert sim.observation_width == sim.observation_height == 256
            recorder = Capture(sim._env, case)
            assert sim.num_steps_wait == recorder.wait and sim._max_episode_steps == case["horizon"]
            recorder.owner = sim
            sim._env = recorder
            ev.rollout(env, **parts, seeds=[seed])
            assert (recorder.output / "outcome.json").is_file()
        finally:
            env.close()


@ev.parser.wrap()
def run(cfg: EvalPipelineConfig):
    device = ev.get_safe_torch_device(cfg.policy.device, log=True)
    assert device.type == "cuda" and cfg.eval.batch_size == 1 and not cfg.eval.use_async_envs
    assert cfg.policy.inference_action_mode == "continuous" and cfg.policy.norm_tag == "libero"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    ev.set_seed(cfg.seed)
    policy = ev.make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=cfg.rename_map)
    policy.eval()
    ev.set_seed(cfg.seed)
    overrides = {"device_processor": {"device": str(policy.config.device)},
                 "rename_observations_processor": {"rename_map": cfg.rename_map}}
    pre, post = ev.make_pre_post_processors(policy_cfg=cfg.policy, pretrained_path=cfg.policy.pretrained_path,
                                            preprocessor_overrides=overrides)
    ep, eo = ev.make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
    parts = dict(policy=policy, env_preprocessor=ep, env_postprocessor=eo, preprocessor=pre, postprocessor=post)
    with torch.no_grad(), torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext():
        for group in cases(opts):
            for case in group:
                episode(cfg, parts, case)


if __name__ == "__main__":
    opts = options()
    if opts.model != "molmo" or opts.checkpoint is None:
        raise ValueError("Supply --model molmo and --checkpoint")
    sys.argv[1:] = [
        "--policy.type=molmoact2", "--policy.checkpoint_path=" + str(opts.checkpoint.resolve(strict=True)),
        "--policy.inference_action_mode=continuous", "--policy.enable_cuda_graph=true", "--policy.norm_tag=libero",
        "--policy.device=cuda", "--env.type=libero", "--env.task=libero_goal", "--env.max_parallel_tasks=1",
        "--eval.batch_size=1", "--eval.n_episodes=1", "--eval.use_async_envs=false",
        "--seed=1000", "--output_dir=" + str(opts.output / "official")]
    run()
