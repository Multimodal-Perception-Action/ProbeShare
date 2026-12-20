"""Generate frozen-teacher supervision on encoded training and calibration windows."""

import argparse
import hashlib
import time

import numpy as np
import torch

from probeshare.model import load_model, summarize_case

from .backend import DroidTeacher, NativeBackend, RoboCasaTeacher, extract_basis
from .common import ROOT, WORK, configure_upstream, save
from .fit import feature_l1


def sample(rng, mean, std, n, maxnorm):
    """Official radial translation distribution; rotation/gripper fixed."""
    h = len(mean)
    actions = np.zeros((n, h, 7), dtype=np.float32)
    for t in range(h):
        radius = rng.uniform(size=n)
        theta1 = rng.uniform(size=n) * 2 * np.pi
        theta2 = rng.uniform(size=n) * 2 * np.pi
        direction = np.stack(
            [
                radius * np.cos(theta1) * np.cos(theta2),
                radius * np.cos(theta1) * np.sin(theta2),
                radius * np.sin(theta1),
            ],
            axis=1,
        ).astype(np.float32)
        xyz = direction * std[t, :3] + mean[t, :3]
        norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
        actions[:, t, :3] = xyz * np.minimum(1.0, maxnorm / np.maximum(norm, 1.0e-12))
    return actions


def candidate_bank(seed, actual):
    h = len(actual)
    rng = np.random.default_rng(seed)
    radius = max(0.05, float(np.linalg.norm(actual[:, :3], axis=1).max()) * 1.05)
    a = sample(rng, np.zeros((h, 7), np.float32), np.full((h, 7), radius, np.float32), 144, radius)
    a[:, :, 3:6] = rng.normal(0, 0.08, size=(144, h, 3)).clip(-0.2, 0.2)
    a[:, :, 6] = rng.normal(0, 0.15, size=(144, h)).clip(-0.3, 0.3)
    ref = np.zeros((1, h, 7), np.float32)
    return np.concatenate([ref, a, actual[None]]), radius


def training_bank(seed, actual, dataset, embodiment=None):
    if dataset == "droid":
        return candidate_bank(seed, actual)[0]
    h = len(actual)
    rng = np.random.default_rng(seed)
    a = sample(rng, np.zeros((h, 7), np.float32), np.full((h, 7), 0.3, np.float32), 144, 0.3)
    a[:, :, 3:6] = 0
    a[:, :, 6] = rng.normal(0, 0.8, size=(144, h)).clip(-0.99, 0.99)
    if embodiment == "franka_omron_state_delta":
        a[:, :, 6] = 0
    return np.concatenate([np.zeros((1, h, 7), np.float32), a, actual[None]])


def source_files(input_dir, args):
    for path in sorted(input_dir.glob("*.pt")):
        shard = int(hashlib.sha256(path.stem.encode()).hexdigest()[:8], 16) % args.shards
        if shard == args.shard:
            yield path


@torch.inference_mode()
def generate(args):
    input_dir = WORK / "encoded" / args.dataset
    expected = 320 if args.dataset == "droid" else 240
    if len(list(input_dir.glob("*.pt"))) != expected:
        raise ValueError(f"Expected {expected} encoded windows in {input_dir}")
    configure_upstream()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    out = WORK / "labels" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    backend = NativeBackend(compiled=True)
    backend.warm(0, 1)
    teacher_record = dict(model_size=backend.model_size)
    for t in range(1, 10):
        backend.warm(t, args.batch)
    model = load_model(ROOT / "weights/initialization.pt", "cuda")
    started = time.time()
    completed = []
    for source in source_files(input_dir, args):
        name = source.stem
        clip = torch.load(source, weights_only=True, map_location="cpu")
        horizons = clip.get(
            "valid_training_horizons",
            [h for h in (1, 5, 9) if h + 1 < int(clip["padding_mask"].sum())],
        )
        assert horizons and horizons[0] == 1, (name, horizons)
        horizon = max(horizons)
        destinations = [out / f"{name}_h{h}.pt" for h in horizons]
        if all(p.exists() for p in destinations):
            completed.append(name)
            continue
        if args.dataset == "droid":
            mode = "recorded" if clip["window"] % 2 == 0 else "planning"
            teacher = DroidTeacher(backend, clip, mode, args.batch)
        else:
            mode = "planning"
            teacher = RoboCasaTeacher(backend, clip, mode, args.batch)
        teacher.goals = teacher.video[0, 2 : 2 + horizon]
        assert len(teacher.goals) == horizon
        teacher.case["goal"] = teacher.goals[-1][None]
        # Recorded actions set the horizon and the DROID sampling radius.
        actual = clip["action"][0, 1 : 1 + horizon, :7].float().numpy()
        seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
        embodiment = clip["embodiment"][0]
        actions = training_bank(seed, actual, args.dataset, embodiment)
        support = actions[:65]
        coords = torch.tensor(
            np.random.default_rng(seed + 1).choice(600 * 1664, 2048, replace=False), device="cuda"
        )
        stamp = time.time()
        observed = teacher.run(support, full=True)
        context = summarize_case(teacher.case)[0]
        model.bind_embodiment(embodiment, mode)
        ctx = model.context(context[None])
        # Choose difficult/useful queries using only the current parent proxy.
        # Their complete teacher outputs are labels, never probe inputs.
        extra = training_bank(seed + 2, actual, args.dataset, embodiment)
        other = training_bank(seed + 4, actual, args.dataset, embodiment)
        pool = np.concatenate([extra[1:145], other[1:81]], 0)
        if args.dataset == "robocasa":
            pool[:, :, 3:6] = 0
        h = horizon
        ref = observed["features"][0, h - 1].cuda().float().flatten()
        z = observed["features"][1:, h - 1].cuda()
        base = extract_basis(z, ref, list(range(64)))
        x, scale, system = model.setup(
            torch.as_tensor(support[None, 1:], device="cuda"), ctx, h - 1
        )
        weights = torch.linalg.solve(system[0], base["coefficients"])
        xx = model.encode(torch.as_tensor(pool[None], device="cuda"), ctx, h - 1)
        coef = model.kernel(xx, x, scale)[0] @ weights
        scores = torch.cat(
            [
                feature_l1(c.contiguous(), base["basis"], ref, teacher.goals[-1].flatten())
                for c in coef.split(32)
            ]
        )
        focused = pool[torch.argsort(scores)[:32].cpu().numpy()]
        rng = np.random.default_rng(seed + 3)
        noisy = focused + rng.normal(
            0, np.array([0.005, 0.005, 0.005, 0.01, 0.01, 0.01, 0.025]), focused.shape
        ).astype(np.float32)
        queries = np.concatenate([actions[81:145], focused, noisy], 0)
        if args.dataset == "robocasa":
            queries[:, :, 3:6] = 0
            queries[:, :, :3] *= np.minimum(
                1, 0.3 / np.maximum(np.linalg.norm(queries[:, :, :3], axis=-1, keepdims=True), 1e-9)
            )
            queries[:, :, 6] = queries[:, :, 6].clip(-0.99, 0.99)
            if embodiment == "franka_omron_state_delta":
                queries[:, :, 6] = 0
        assert len(queries) == 128
        queried = teacher.run(queries, coords=coords)
        all_actions = torch.from_numpy(np.concatenate([support, queries], 0))
        for h, dest in zip(horizons, destinations):
            ref = observed["features"][0, h - 1].cuda().float().flatten()
            z = observed["features"][1:, h - 1].cuda()
            bases = {}
            for count in (32, 64):
                selected = (
                    np.random.default_rng(431).choice(64, count, replace=False).tolist()
                    if count == 32
                    else list(range(64))
                )
                bases[count] = {k: v.cpu() for k, v in extract_basis(z, ref, selected).items()}
            row = dict(
                name=name,
                task="DROID" if args.dataset == "droid" else clip["record"]["task"],
                dataset=args.dataset,
                embodiment=embodiment,
                demo=clip["record"]["episode"],
                window=clip["window"],
                split=clip["split"],
                horizon=h,
                teacher_mode=mode,
                source_id=clip["id"],
                predictor_calls_per_action=teacher.action_repeat,
                valid_training_horizons=horizons,
                actions=all_actions[:, :h],
                query_ids=torch.arange(65, 193),
                context=context.cpu(),
                coordinates=coords.cpu(),
                query_labels=queried["features"][:, h - 1].clone(),
                query_scores=queried["step_scores"][:, h - 1].clone(),
                probe_scores=observed["step_scores"][:, h - 1].clone(),
                reference=ref.cpu(),
                goal=teacher.goals[h - 1].flatten().cpu(),
                bases=bases,
                full_feature_coordinates=600 * 1664,
                teacher_frozen=True,
                teacher=teacher_record,
                candidate_translation_maxnorm=0.3
                if args.dataset == "robocasa"
                else float(np.linalg.norm(actions[1:65, :, :3], axis=-1).max()),
                candidate_rotation_mode="zero" if args.dataset == "robocasa" else "full7d",
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            )
            temporary = dest.with_suffix(".tmp")
            torch.save(row, temporary)
            temporary.replace(dest)
        completed.append(name)
        save(
            out / f"progress_{args.shard}.json",
            dict(completed=len(completed), last=name, seconds=time.time() - started, mode=mode),
        )
        print("TEACHER_LABELS", name, mode, round(time.time() - stamp, 2), flush=True)
        del observed, queried, teacher, clip, base, bases, row, z, coef
    save(
        out / f"complete_{args.shard}.json",
        dict(
            complete=True,
            windows=completed,
            seconds=time.time() - started,
            shards=args.shards,
            teacher_frozen=True,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("robocasa", "droid"))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--memory-fraction", type=float, default=0.95)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.batch < 1 or not 0 < args.memory_fraction <= 1:
        parser.error("Invalid shard, batch size or memory fraction")
    generate(args)


if __name__ == "__main__":
    main()
