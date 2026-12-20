"""Run one closed-loop RoboCasa episode using dense CEM or ProbeShare."""

import argparse
import hashlib
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from probeshare import SharedPlanner, load_model, search

from .common import CHECKPOINTS, ROOT, WORK, configure_upstream, save
from .simulator import environment, initial_observations, obs_digest

TASKS = {
    "reach": "Reach",
    "object-reach": "ObjectReach",
    "obstacle": "ObstacleReach",
    "push": "ObjectPush",
}


def paper_start(task, label):
    """Resolve one of the four fixed starts for a task in Table 1."""
    data = json.loads((ROOT / "splits/evaluation.json").read_text(encoding="utf-8"))
    row = data[task][label]
    return row["scene"], row["seed"]


def profile(args):
    short = args.task in ("Reach", "ObjectReach")
    dense = args.method == "dense"
    return dict(
        task=args.task,
        method=args.method,
        scene=args.scene,
        seed=args.seed,
        steps=1 if args.first_only else (5 if short else 18),
        horizon=1 if short else 5,
        embodiment="franka_omron" if short else "franka_omron_state_delta",
        candidates=args.candidates,
        elites=20,
        iterations=args.rounds,
        repeat=2,
        batch=16 if dense else 8,
        compiled=(dense or short) and not args.eager,
        attention=args.attention,
        audit=args.audit,
        object="mug" if args.task == "ObjectReach" else None,
        first_only=args.first_only,
    )


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def metric(task, rows):
    if task in ("Reach", "ObjectReach"):
        return float(np.mean([r["reward"] for r in rows]))
    if task == "ObstacleReach":
        return rows[-1]["reward"]
    return float(rows[-1]["distance"] < rows[-1]["start_distance"])


@torch.inference_mode()
def evaluate(args, settings, destination):
    configure_upstream()
    from app.robo_jepa.utils import build_encoder

    from .backend import FastTeacher, NativeBackend, OnlineTeacher

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    dense = args.method == "dense"
    kernel = None if dense else load_model(args.checkpoint, "cuda")
    backend = NativeBackend(compiled=settings["compiled"], attention=args.attention)
    for n in [1, 16] if dense else [1, 4, 8]:
        for t in range(min(backend.cache_len, 2 * settings["horizon"]) + 1):
            backend.warm(t, n)
    encoder = build_encoder(
        version="v21",
        device="cuda",
        use_proj=False,
        filename=str(CHECKPOINTS / "vjepa2_1_vitG_target_only.pt"),
        max_num_frames=16,
    )
    backend.wm.encoder = encoder.eval().requires_grad_(False)

    def encode(obs):
        images = np.stack([obs["img_0"], obs["img_1"]])
        z = backend.wm.encode(images, size=(240, 320), device="cuda", dtype=torch.bfloat16)
        return z.reshape(1, 600, 1664).float()

    env = environment(args.task, args.scene, args.seed)
    try:
        obs, goal = initial_observations(env, args)
        target = encode(goal)
        history = deque([obs], maxlen=2)
        features = deque([encode(obs)], maxlen=2)
        rows = []
        previous = None
        report = dict(
            complete=False,
            settings=settings,
            initial=obs_digest(obs),
            goal=obs_digest(goal),
            device=torch.cuda.get_device_name(),
            records=rows,
        )
        if not dense:
            report["metric_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        for t in range(settings["steps"]):
            horizon = min(settings["horizon"], (5 if settings["horizon"] == 1 else 18) - t)
            start = clock()
            source = OnlineTeacher(
                backend, list(history), list(features), target, settings["embodiment"]
            )
            teacher = FastTeacher(source, settings["batch"])
            if dense:

                def score(actions):
                    return teacher.run(actions, terminal_only=True)["scores"].cpu().numpy()
            else:
                planner = SharedPlanner(
                    teacher,
                    kernel,
                    horizon,
                    settings["embodiment"],
                    append_probes=args.method != "init-only",
                    learned_similarity=args.method != "geometry",
                    directional=args.method != "no-direction",
                    capture_prefix=args.audit,
                )
                score = planner.score
            result = search(
                score,
                horizon,
                51000 + args.seed * 100 + t,
                iterations=settings["iterations"][int(t > 0)],
                candidates=settings["candidates"],
                use_gripper=args.task == "ObjectReach",
                previous=previous,
            )
            seconds = clock() - start
            plan = result["action"]
            previous = plan[1:]
            row = dict(
                step=t + 1,
                seconds=seconds,
                action=plan[0].tolist(),
                first_population=hashlib.sha256(result["first"].tobytes()).hexdigest(),
                rollouts=teacher.logical_actions,
                batch_slots=teacher.physical_actions,
            )
            if not dense:
                row["rounds"] = planner.rounds
            if args.audit:
                # Read the H-step weights on the probes' first-step grids, then run
                # a separate same-action dense audit before the environment moves.
                if not dense:
                    shared = planner.predict(plan[None], first_step=True)
                audit = FastTeacher(source, settings["batch"])
                ref = audit.run(
                    plan[None, :1], full=True, terminal_only=True, feature_dtype=torch.float32
                )["features"][:, 0]
            obs, reward, _, info = env.step(plan[0])
            history.append(obs)
            features.append(encode(obs))
            if args.audit:
                row["dense_next_l1"] = float((ref - features[-1]).abs().mean())
                if not dense:
                    row["shared_next_l1"] = float((shared - features[-1]).abs().mean())
            tag = {"ObjectPush": "object_push", "ObjectReach": "object_reach"}.get(
                args.task, "reach"
            )
            row.update(
                reward=float(reward),
                distance=float(info[tag + "_distance_to_goal"]),
                start_distance=float(info[tag + "_d0"]),
            )
            rows.append(row)
            print(
                f"{args.method} {args.task} {t + 1}/{settings['steps']} {seconds:.3f} s", flush=True
            )
            save(destination, report)
        report.update(complete=True, planning_seconds=sum(r["seconds"] for r in rows))
        if not args.first_only:
            report["metric"] = metric(args.task, rows)
        save(destination, report)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument(
        "--method",
        choices=("probeshare", "dense", "init-only", "geometry", "no-direction"),
        default="probeshare",
    )
    parser.add_argument("--start", choices=list("ABCD"), help="Fixed start for this task")
    parser.add_argument("--scene", type=int, choices=range(10), help="Custom kitchen ID")
    parser.add_argument("--seed", type=int, help="Custom task seed")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights/action_response.pt")
    parser.add_argument(
        "--first-only",
        action="store_true",
        help="Run the first decision with the full task horizon",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Measure next-step feature errors in a separate accuracy run",
    )
    parser.add_argument("--attention", choices=("sdpa", "sdpa_cudnn"), default="sdpa")
    parser.add_argument("--eager", action="store_true", help="Disable compilation for debugging")
    parser.add_argument("--candidates", type=int, default=1024)
    parser.add_argument("--rounds", nargs=2, type=int, default=[15, 10], metavar=("FIRST", "LATER"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print settings without loading the simulator or models",
    )
    parser.add_argument("--output", type=Path, help="New JSON file for this run")
    args = parser.parse_args()
    if args.start is not None:
        if args.scene is not None or args.seed is not None:
            parser.error("Use either --start or a custom --scene and --seed pair")
        args.scene, args.seed = paper_start(args.task, args.start)
    elif args.scene is None or args.seed is None:
        parser.error("Specify --start or both --scene and --seed")
    if args.candidates < 20 or min(args.rounds) < 1 or not 0 <= args.seed <= 42000000:
        parser.error(
            "Use at least 20 candidates, positive rounds and a nonnegative seed up to 42000000"
        )
    args.task = TASKS[args.task]
    settings = profile(args)
    print(json.dumps(settings, indent=2))
    if args.dry_run:
        return
    if not torch.cuda.is_available():
        parser.error("The RoboJEPA evaluation requires a CUDA GPU")
    destination = (
        args.output
        or WORK
        / "episodes"
        / f"{args.task}-{args.method}-{args.scene}-{args.seed}-{time.time_ns()}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as f:
        json.dump(dict(settings=settings, complete=False), f)
    print(destination, flush=True)
    evaluate(args, settings, destination)


if __name__ == "__main__":
    main()
