import asyncio
from collections import deque

import numpy as np

from replication.simulation.capture import Capture
from replication.simulation.inputs import cases, options, task_object


def setup(opts):
    address = "127.0.0.1"
    if opts.model.startswith("pi"):
        import main as ev

        policy = ev._websocket_client_policy.WebsocketClientPolicy(address, opts.port)
        return ev, policy, ev._get_libero_env
    if opts.model == "dm05":
        from evaluation.evaluator import libero_evaluator as ev
        from omegaconf import OmegaConf

        if opts.config is None:
            raise ValueError("Supply --config for DM0.5")
        cfg = OmegaConf.load(str(opts.config))
        cfg.num_trails_per_task = 1
        cfg.base_url = "http://%s:%d" % (address, opts.port)
        cfg.output_dir = str(opts.output / "official")
        assert cfg.api_style == "legacy" and cfg.replan_step == 10 and cfg.seed == 7
        assert cfg.send_state and list(cfg.send_image) == ["image", "wrist_image"]
        runner = ev.LiberoEvaluator(cfg, {"videos_dir": opts.output / "official/videos"})
        runner.model = runner.setup_model()
        return ev, runner.model, runner._get_libero_env
    if opts.model == "jepa":
        from examples.LIBERO import eval_libero as ev

        if opts.checkpoint is None:
            raise ValueError("Supply --checkpoint for VLA-JEPA")
        args = ev.Args(host=address, port=opts.port, pretrained_path=str(opts.checkpoint.absolute()),
                       task_suite_name="libero_goal", num_trials_per_task=1, with_state="true",
                       video_out_path=str(opts.output / "official"))
        policy = ev.M1Inference(policy_ckpt_path=args.pretrained_path, host=address,
                                port=opts.port, image_size=args.resize_size)
        return ev, policy, ev._get_libero_env
    raise ValueError("Use the separate MolmoAct2 entry point")


def episode(case, ev, policy, make_env):
    assert ev.LIBERO_ENV_RESOLUTION == 256
    base, text = make_env(task_object(case), 256, 7)
    try:
        assert text == case["command"]
        env = Capture(base, case)
        model = case["model"]
        if model == "jepa":
            policy.reset(task_description=text)
        env.reset()
        if model == "dm05":
            policy.reset()
        obs = env.set_init_state(np.asarray(case["initial"], dtype=np.float64))
        for _ in range(env.wait):
            obs, _, _, _ = env.step(ev.LIBERO_DUMMY_ACTION)
        plan = deque()
        chunk = 0
        for step in range(case["horizon"]):
            if not plan:
                images = [np.ascontiguousarray(obs[k][::-1, ::-1])
                          for k in ("agentview_image", "robot0_eye_in_hand_image")]
                state = np.concatenate([obs["robot0_eef_pos"], ev._quat2axisangle(obs["robot0_eef_quat"]),
                                        obs["robot0_gripper_qpos"]])
                if model.startswith("pi"):
                    front, wrist = [ev.image_tools.convert_to_uint8(ev.image_tools.resize_with_pad(i, 224, 224))
                                    for i in images]
                    index = 3 * (int(case["number"]) - 1) + case["repeat"]
                    request = {"observation/image": front, "observation/wrist_image": wrist,
                               "observation/state": state, "prompt": text, "trial_chunk": chunk,
                               "trial_index": index if case["condition"] == "c3" else -1}
                    actions = policy.infer(request)["actions"]
                    if len(actions) < 5:
                        raise ValueError("Incomplete proposal")
                    plan.extend(actions[:5].tolist())
                    chunk += 1
                elif model == "jepa":
                    raw = policy.step(images=images, task_description=text, step=step,
                                      state=np.expand_dims(state, axis=0))["raw_action"]
                    pos, rot, grip = [np.asarray(raw[k], dtype=np.float32).reshape(-1)
                                      for k in ("world_vector", "rotation_delta", "open_gripper")]
                    assert (pos.size, rot.size, grip.size) == (3, 3, 1)
                    plan.append(np.concatenate([pos, rot, ev._binarize_gripper_open(grip)]).tolist())
                else:
                    resized = [ev.convert_to_uint8(ev.resize_with_pad(i, 256, 256)) for i in images]
                    plan.append(policy.step(dict(state=state, image=resized), text, episode_first_frame=step == 0))
            obs, _, done, _ = env.step(plan.popleft())
            if done:
                break
        assert (case["folder"] / "outcome.json").is_file()
    finally:
        base.close()


def factory(build, case):
    def create():
        return Capture(build(), case)
    return create


async def parallel(opts):
    from experiments.libero import eval_libero_parallel as ev

    ev.ensure_libero_import()
    ev.ensure_libero_config()
    async with ev.MultiPolicyWSClient("ws://127.0.0.1:%d" % opts.port, 3, timeout_s=300.0) as policy:
        for group in cases(opts):
            assert len({c["command"] for c in group}) == 1
            task = task_object(group[0])
            envs = [factory(ev._make_env_fn(task_object(c), 256, 7), c) for c in group]
            vec = await asyncio.to_thread(ev.LiberoAsyncVectorEnv, env_fns=envs,
                                          dummy_env_fn=ev._make_dummy_env_fn(task, 256, 7))
            try:
                await ev.run_parallel_task(task_id=int(group[0]["number"]) - 1, task_description=task.language,
                                           initial_states=[np.asarray(c["initial"], dtype=np.float64) for c in group],
                                           num_trials=3, max_steps=group[0]["horizon"], num_steps_wait=20,
                                           num_parallel=3, client=policy, vec_env=vec, embodiment_type="libero",
                                           save_videos=False, output_dir=opts.output)
                assert all((c["folder"] / "outcome.json").is_file() for c in group)
            finally:
                await asyncio.to_thread(vec.close)


if __name__ == "__main__":
    args = options()
    if args.model == "g05":
        asyncio.run(parallel(args))
    else:
        evaluators = setup(args)
        np.random.seed(7)
        for trial in cases(args):
            for member in trial:
                episode(member, *evaluators)
