"""Encode two training windows per trajectory from the released split lists."""

import argparse
import hashlib
import json
import time

from .common import CHECKPOINTS, DATA, ROOT, WORK, configure_upstream, save


def cohort(domain):
    return json.loads((ROOT / "splits" / (domain + ".json")).read_text(encoding="utf-8"))


def encode_droid(args):
    import torch
    from app.robo_jepa.utils import build_encoder
    from scripts.evals.eval_droid_holdout import (
        CAMERAS,
        EMBODIMENT,
        EVAL_AUGS,
        FPS,
        FRAMES_PER_CLIP,
        GRIPPER_DIM,
        INTERMEDIATE_FRAMES_FPS,
        JOINTS_DIM,
        PAD_SIZE,
        POSE_DIM,
        RAW_FPS,
        VIEW_MAP,
        RobotVideoDataset,
        make_transforms,
        seed_all,
    )

    records = cohort("droid")
    out = WORK / "encoded/droid"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.set_float32_matmul_precision("highest")
    dataset = RobotVideoDataset(
        dataset_name="DROID_training_response",
        data_path=None,
        cameras=CAMERAS,
        view_map=VIEW_MAP,
        embodiment_name=EMBODIMENT,
        raw_fps=RAW_FPS,
        fps=FPS,
        pose_dim=POSE_DIM,
        gripper_dim=GRIPPER_DIM,
        joints_dim=JOINTS_DIM,
        intermediate_frames_fps=INTERMEDIATE_FRAMES_FPS,
        s3_profile=None,
        s3_prefix=str(DATA / "droid/converted") + "/",
        pad_size=PAD_SIZE,
        frames_per_clip=FRAMES_PER_CLIP,
        min_length_to_drop=4,
        min_size=None,
        transform=make_transforms(**EVAL_AUGS),
        read_intermediate_frames=False,
        action_source="state_delta",
    )
    indices = {str(row.path): i for i, row in dataset.samples.iterrows()}
    assert set(indices) == {r["episode"] for r in records}
    encoder = build_encoder(
        version="v21",
        device="cuda",
        use_proj=False,
        filename=str(CHECKPOINTS / "vjepa2_1_vitG_target_only.pt"),
        max_num_frames=16,
    )
    encoder.eval()
    encoder.requires_grad_(False)
    started = time.time()
    completed = []
    for number, record in enumerate(records):
        if number % args.shards != args.shard:
            continue
        for window in range(2):
            name = f"droid_{number:04d}_w{window}"
            dst = out / (name + ".pt")
            if dst.exists():
                completed.append(name)
                continue
            seed = int(
                hashlib.sha256((record["episode"] + str(window)).encode()).hexdigest()[:8], 16
            )
            seed_all(seed)
            # load_element avoids the official __getitem__ fallback to another
            # random episode, which could silently cross our split boundary.
            index = indices[record["episode"]]
            try:
                rgb, _, action, state, extrinsics, mask, views, dt, start, traj, emb = (
                    dataset.load_element(dataset.samples.iloc[index], index)
                )
            except Exception as exc:
                raise RuntimeError(f"Error loading {name} from {record['episode']}") from exc
            assert traj == record["episode"]
            c, v, t, height, width = rgb.shape
            frames = rgb.permute(2, 1, 0, 3, 4).reshape(t * v, c, height, width)
            features = []
            stamp = time.time()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for lo in range(0, len(frames), args.frame_batch):
                    images = frames[lo : lo + args.frame_batch].cuda().to(torch.bfloat16)
                    features.append(encoder(images.unsqueeze(2).float()).to(torch.bfloat16).cpu())
            payload = dict(
                features=torch.cat(features).reshape(1, t, v, height // 16, width // 16, 1664),
                action=action[None],
                state=state[None],
                padding_mask=mask[None],
                view_list=views[None],
                embodiment=[str(emb)],
                id=f"{traj}@{int(start)}",
                name=name,
                record=record,
                window=window,
                split=record["split"],
                seed=seed,
                valid_training_horizons=[h for h in (1, 5, 9) if h + 1 < int(mask.sum())],
                encoder_dtype="fp32 weights, bf16 autocast; independent image encoding",
            )
            torch.save(payload, dst.with_suffix(".tmp"))
            dst.with_suffix(".tmp").replace(dst)
            completed.append(name)
            save(
                out / f"progress_shard{args.shard}.json",
                dict(completed=len(completed), last=name, seconds=time.time() - started),
            )
            print("ENCODED", name, record["split"], round(time.time() - stamp, 2), flush=True)
    save(
        out / f"complete_shard{args.shard}.json",
        dict(
            complete=True,
            completed=completed,
            seconds=time.time() - started,
            shards=args.shards,
            official_transform=True,
            future_frames_encoded_independently=True,
        ),
    )
    print("ENCODING_COMPLETE", args.shard, len(completed), flush=True)


def encode_robocasa(args):
    fractions = (0.25, 0.65)
    import numpy as np
    import pandas as pd
    import torch
    from app.robo_jepa.transforms import make_transforms
    from app.robo_jepa.utils import build_encoder
    from decord import VideoReader, cpu
    from scipy.spatial.transform import Rotation
    from scripts.evals.eval_droid_holdout import EVAL_AUGS, seed_all

    records = cohort("robocasa")
    out = WORK / "encoded/robocasa"
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    encoder = build_encoder(
        version="v21",
        device="cuda",
        use_proj=False,
        filename=str(CHECKPOINTS / "vjepa2_1_vitG_target_only.pt"),
        max_num_frames=16,
    )
    encoder.eval()
    encoder.requires_grad_(False)
    transform = make_transforms(**EVAL_AUGS)
    started = time.time()
    done = []
    for number, r in enumerate(records):
        if number % args.shards != args.shard:
            continue
        root = DATA / "robocasa" / r["task"] / "lerobot"
        df = pd.read_parquet(root / "data/chunk-000" / (r["episode"] + ".parquet"))
        states = np.stack(df["observation.state"]).astype(np.float32)
        commands = np.stack(df["action"]).astype(np.float32)
        assert states.shape[1] == 16 and commands.shape[1] == 12
        for window, fraction in enumerate(fractions):
            name = f"robocasa_{r['task']}_{r['episode']}_w{window}"
            dst = out / (name + ".pt")
            if dst.exists():
                done.append(name)
                continue
            seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
            seed_all(seed)
            start = int(max(0, len(df) - 65) * fraction)
            ids = start + np.arange(16) * 4
            assert ids[-1] + 4 < len(df), (name, len(df))
            videos = []
            for cam in ["robot0_agentview_left", "robot0_eye_in_hand"]:
                path = (
                    root
                    / "videos/chunk-000"
                    / ("observation.images." + cam)
                    / (r["episode"] + ".mp4")
                )
                vr = VideoReader(str(path), ctx=cpu(0), num_threads=2)
                images = vr.get_batch(ids).asnumpy()
                video, _ = transform(images)
                videos.append(video)
            rgb = torch.stack(videos, 1)
            c, v, t, height, width = rgb.shape
            frames = rgb.permute(2, 1, 0, 3, 4).reshape(t * v, c, height, width)
            parts = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for lo in range(0, len(frames), args.frame_batch):
                    parts.append(
                        encoder(
                            frames[lo : lo + args.frame_batch]
                            .cuda()
                            .to(torch.bfloat16)
                            .unsqueeze(2)
                            .float()
                        )
                        .to(torch.bfloat16)
                        .cpu()
                    )
            # Native proprio = base xyz+xyzw, relative EE xyz+quat xyz, finger half width.
            native = np.concatenate([states[ids, :13], states[ids, 14:15]], -1)
            summary = np.concatenate(
                [
                    states[ids, 7:10],
                    Rotation.from_quat(states[ids, 10:14]).as_euler("xyz"),
                    (1 - states[ids, 14:15] / 0.04).clip(0, 1),
                ],
                -1,
            ).astype(np.float32)
            planner = np.zeros((16, 7), np.float32)
            planner[:-1, :3] = np.diff(states[ids, 7:10], axis=0)
            planner[:-1, 6] = -np.diff(states[ids, 14], axis=0) / 0.04
            native_deltas = np.zeros((16, 14), np.float32)
            native_deltas[:-1] = np.diff(native, axis=0)
            chunks = np.stack([commands[i : i + 4].flatten() for i in ids])
            payload = dict(
                features=torch.cat(parts).reshape(1, t, v, height // 16, width // 16, 1664),
                action=torch.tensor(planner)[None],
                state=torch.tensor(summary)[None],
                native_state=torch.tensor(native)[None],
                native_state_delta=torch.tensor(native_deltas)[None],
                native_commands=torch.tensor(chunks)[None],
                view_list=torch.tensor([[0, 2]]),
                padding_mask=torch.ones(1, t),
                dt=torch.full((1, t), 0.2),
                id=f"{r['task']}/{r['episode']}@{start}",
                name=name,
                record=r,
                window=window,
                split=r["split"],
                dataset="RoboCasa",
                embodiment=["franka_omron_state_delta" if window == 0 else "franka_omron"],
                source_frame_indices=ids.tolist(),
                native_state_schema="base_xyz,base_xyzw,ee_xyz,ee_quat_xyz,gripper_half_width",
            )
            torch.save(payload, dst.with_suffix(".tmp"))
            dst.with_suffix(".tmp").replace(dst)
            done.append(name)
            save(
                out / f"progress_{args.shard}.json",
                dict(completed=len(done), last=name, seconds=time.time() - started),
            )
            print("ROBOCASA_ENCODED", name, payload["embodiment"], flush=True)

    save(
        out / f"complete_{args.shard}.json",
        dict(complete=True, windows=done, seconds=time.time() - started),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("droid", "robocasa"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--frame-batch", type=int, default=4)
    parser.add_argument("--memory-fraction", type=float, default=0.95)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        not 0 <= args.shard < args.shards
        or args.frame_batch < 1
        or not 0 < args.memory_fraction <= 1
    ):
        parser.error("Invalid shard, frame batch or memory fraction")
    if args.dry_run:
        entries = cohort(args.domain)[args.shard :: args.shards]
        print(f"{args.domain}: {len(entries)} trajectories, {2 * len(entries)} windows")
        return
    configure_upstream()
    if args.domain == "droid":
        encode_droid(args)
    else:
        encode_robocasa(args)


if __name__ == "__main__":
    main()
