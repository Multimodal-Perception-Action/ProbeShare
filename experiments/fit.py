"""Fit the action metric on saved teacher responses and select it on calibration data."""

import argparse
import hashlib
import json
import os
import time
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from probeshare import load_model

from .common import ROOT, WORK, save


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def feature_l1(coefficients, basis, reference, goal):
    # Same BF16 low-rank multiplication and FP32 reference as LearnedField.decode.
    reconstructed = reference + (coefficients.to(torch.bfloat16) @ basis).float()
    return (reconstructed - goal).abs().mean(-1)


def predict(model, row, count):
    h = row["horizon"]
    base = row["bases"][count]
    model.bind_embodiment(row.get("embodiment", "droid"), row.get("teacher_mode", "planning"))
    ctx = model.context(row["context"][None].float())
    actions = row["actions"]
    selected = base["selected"]
    x, scale, system = model.setup(actions[None, 1:65], ctx, h - 1)
    query = model.encode(actions[None, row["query_ids"]], ctx, h - 1)
    block = system[0][selected][:, selected]
    weights = torch.linalg.solve(block, base["coefficients"])
    coefficients = model.kernel(query, x[:, selected], scale)[0] @ weights
    scores = torch.cat(
        [
            feature_l1(c.contiguous(), base["basis"], row["reference"], row["goal"])
            for c in coefficients.split(32)
        ]
    )
    coords = row["coordinates"]
    pred = (
        row["reference"][coords][None]
        + (coefficients.to(torch.bfloat16) @ base["basis"][:, coords]).float()
    )
    return pred, scores, coefficients


class Rows:
    def __init__(self, files, cache_gb):
        self.files = files
        self.cache = OrderedDict()
        self.bytes = 0
        self.cap = cache_gb * 1024**3

    def cpu(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index][0]
        # Memory-map tensor storage so the metadata scan does not read every
        # large feature basis; only the bases actually used are paged in.
        p = self.files[index]
        r = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
        size = p.stat().st_size
        while self.cache and self.bytes + size > self.cap:
            _, (_, old) = self.cache.popitem(last=False)
            self.bytes -= old
        if size <= self.cap:
            self.cache[index] = (r, size)
            self.bytes += size
        return r

    def gpu(self, index, count=None):
        def move(x):
            if isinstance(x, torch.Tensor):
                return x.cuda(non_blocking=False)
            if isinstance(x, dict):
                return {k: move(v) for k, v in x.items()}
            return x

        row = self.cpu(index)
        if count is not None:
            row = {**row, "bases": {count: row["bases"][count]}}
        return move(row)


@torch.no_grad()
def evaluate(model, rows, indices):
    model.eval()
    records = []
    for i in indices:
        row = rows.gpu(i)
        for count in (32, 64):
            p, s, _ = predict(model, row, count)
            truth = row["query_scores"]
            feature = float((p - row["query_labels"].float()).abs().mean())
            for group, sl in [("random", slice(0, 64)), ("focused", slice(64, 128))]:
                pp = s[sl].float().cpu().numpy()
                yy = truth[sl].float().cpu().numpy()
                corr = float(spearmanr(pp, yy).statistic)
                if not np.isfinite(corr):
                    corr = 0.0
                scale = max(float(yy.std()), 0.002)
                mae = float(np.abs(pp - yy).mean())
                regret = float(yy[pp.argmin()] - yy.min())
                objective = (
                    1 - corr + 0.15 * mae / scale + 0.1 * regret / scale + 0.05 * feature / 0.1
                )
                records.append(
                    dict(
                        name=row["name"],
                        dataset=row["dataset"],
                        horizon=row["horizon"],
                        count=count,
                        group=group,
                        spearman=corr,
                        cost_mae=mae,
                        regret=regret,
                        teacher_feature_l1_sampled=feature,
                        objective=objective,
                        weight=0.75 if group == "random" else 0.25,
                    )
                )
        del row, p, s

    def means(rr):
        return {
            k: float(np.average([r[k] for r in rr], weights=[r["weight"] for r in rr]))
            for k in ("objective", "spearman", "cost_mae", "regret", "teacher_feature_l1_sampled")
        }

    # Equal domain weight prevents the larger DROID cohort from dominating.
    domains = {
        d: means([r for r in records if r["dataset"] == d])
        for d in sorted({r["dataset"] for r in records})
    }
    overall = {
        k: float(np.mean([v[k] for v in domains.values()])) for k in next(iter(domains.values()))
    }
    return dict(**overall, domains=domains, records=records)


def score_loss(pred, target):
    scale = target.std(-1).clamp_min(0.002)
    cost = ((pred - target).abs().mean(-1) / scale).mean()
    pc = pred - pred.mean(-1, keepdim=True)
    yc = target - target.mean(-1, keepdim=True)
    correlation = (pc * yc).sum(-1) / (pc.square().sum(-1) * yc.square().sum(-1)).clamp_min(
        1e-12
    ).sqrt()
    gap = target[:, :, None] - target[:, None, :]
    mask = gap.abs() > 2e-4
    violations = (
        torch.relu(0.0002 - gap.sign() * (pred[:, :, None] - pred[:, None, :]))
        / scale[:, None, None]
    )
    rank = violations[mask].mean() if mask.any() else pred.sum() * 0
    return cost + 0.3 * (1 - correlation).mean() + rank


def feature_loss(pred, target, reference):
    """Match sampled feature values and differences between adjacent queries."""
    scale = (target - reference[None]).abs().mean().clamp_min(0.005)
    value = (pred - target).abs().mean() / scale
    differences = (pred[1:] - pred[:-1]) - (target[1:] - target[:-1])
    return value + 0.25 * differences.abs().mean() / scale


def prepare_cache(files, folder):
    folder.mkdir(exist_ok=True)
    targets = []
    for i, path in enumerate(files):
        dest = folder / (path.parent.name + "__" + path.name)
        targets.append(dest)
        row = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        seed = int(hashlib.sha256(path.name.encode()).hexdigest()[:8], 16)
        coords = torch.from_numpy(
            np.random.default_rng(seed + 29).choice(600 * 1664, 8192, replace=False)
        )
        ft = row["coordinates"]
        item = {
            k: row[k]
            for k in [
                "name",
                "dataset",
                "embodiment",
                "split",
                "horizon",
                "context",
                "actions",
                "query_ids",
                "query_labels",
                "query_scores",
                "source_id",
                "teacher_mode",
            ]
        }
        item.update(
            reference_feature=row["reference"][ft].clone(),
            goal_feature=row["goal"][ft].clone(),
            reference_score=row["probe_scores"][0].clone(),
            reference_score_coordinates=row["reference"][coords].clone(),
            goal_score_coordinates=row["goal"][coords].clone(),
            bases={},
        )
        for count, base in row["bases"].items():
            item["bases"][count] = dict(
                selected=base["selected"].clone(),
                coefficients=base["coefficients"].clone(),
                feature_basis=base["basis"][:, ft].clone(),
                score_basis=base["basis"][:, coords].clone(),
            )
        temporary = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
        torch.save(item, temporary)
        temporary.replace(dest)
        if i % 100 == 0:
            print("CACHE", i, len(files), flush=True)
    return targets


def to_gpu(x):
    if isinstance(x, torch.Tensor):
        return x.cuda()
    if isinstance(x, dict):
        return {k: to_gpu(v) for k, v in x.items()}
    return x


def predict_compact(model, row, count):
    model.bind_embodiment(row["embodiment"], row["teacher_mode"])
    h = row["horizon"]
    base = row["bases"][count]
    context = model.context(row["context"][None].float())
    aa = row["actions"]
    x, scale, system = model.setup(aa[None, 1:65], context, h - 1)
    q = model.encode(aa[None, row["query_ids"]], context, h - 1)
    ids = base["selected"]
    weights = torch.linalg.solve(system[0][ids][:, ids], base["coefficients"])
    coeff = model.kernel(q, x[:, ids], scale)[0] @ weights
    pred = (
        row["reference_feature"][None] + (coeff.to(torch.bfloat16) @ base["feature_basis"]).float()
    )
    reference = row["reference_score_coordinates"]
    goal = row["goal_score_coordinates"]
    # Reference-centering cancels scene-dependent sampling offsets.
    z = reference[None] + (coeff.to(torch.bfloat16) @ base["score_basis"]).float()
    score = (
        row["reference_score"] + (z - goal[None]).abs().mean(-1) - (reference - goal).abs().mean()
    )
    return pred, score


def fit(args, files):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(17)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    rng = np.random.default_rng(17)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    cache = prepare_cache(files, out / "cache")
    # Some source labels are tensor views into a multi-step storage. Mapping
    # avoids reading unused steps merely to load one compact horizon row.
    small = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in cache]
    train = [i for i, r in enumerate(small) if r["split"] == "train"]
    val = [i for i, r in enumerate(small) if r["split"] == "calibration"]
    train_ids = {(small[i]["dataset"], small[i]["source_id"].split("@")[0]) for i in train}
    val_ids = {(small[i]["dataset"], small[i]["source_id"].split("@")[0]) for i in val}
    if train_ids & val_ids or not train or not val or len(train) + len(val) != len(files):
        raise ValueError("Training and calibration need nonempty disjoint trajectory sets")
    train_counts = Counter(small[i]["dataset"] for i in train)
    save(
        out / "data_manifest.json",
        dict(
            train_rows=len(train),
            calibration_rows=len(val),
            train_trajectories=len(train_ids),
            calibration_trajectories=len(val_ids),
            test_data_used=False,
            datasets=dict(train_counts),
            files=[str(p) for p in files],
        ),
    )
    # Keep only the small training tensors on the otherwise available GPU.
    for i in train:
        small[i] = to_gpu(small[i])
    print("CACHE_READY", len(train), len(val), torch.cuda.memory_allocated(), flush=True)
    parent = Path(args.parent)
    parent_hash = digest(parent)
    model = load_model(parent, "cuda").requires_grad_(True)
    parameters = list(model.parameters())
    groups = [
        dict(params=list(model.context.parameters()), lr=args.lr * 0.1),
        dict(
            params=[p for n, p in model.named_parameters() if not n.startswith("context.")],
            lr=args.lr,
        ),
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.003)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=3, min_lr=1e-6)
    full = Rows(files, 35)
    started = time.time()
    initial = evaluate(model, full, val)
    save(out / "initial.json", initial)
    best = initial["objective"]
    stale = 0
    history = []

    def checkpoint(epoch):
        state = dict(
            architecture=model.architecture,
            score_mode=model.score_mode,
            active_horizons=list(model.active_horizons),
            state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
            epoch=epoch,
            parent_sha256=parent_hash,
            trainable_parameters=sum(p.numel() for p in parameters),
            frozen_backbone=True,
        )
        torch.save(state, out / "best.tmp")
        (out / "best.tmp").replace(out / "best.pt")

    checkpoint(0)
    save(
        out / "config.json",
        dict(
            arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            parent_sha256=parent_hash,
            trainable_parameters=sum(p.numel() for p in parameters),
            training_score_coordinates=8192,
            feature_supervision_coordinates=2048,
            validation_score_coordinates=600 * 1664,
            rank=16,
            support_counts=[32, 64],
            teacher_not_loaded_in_training=True,
        ),
    )
    print(
        "CONDITIONED_INITIAL",
        json.dumps({k: v for k, v in initial.items() if k != "records"}),
        flush=True,
    )
    reason = "epoch_cap"
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        losses = []
        stamp = time.time()
        order = rng.permutation(train)
        for j, i in enumerate(order):
            row = small[i]
            p, s = predict_compact(model, row, int(rng.choice([32, 64])))
            feat = feature_loss(p, row["query_labels"].float(), row["reference_feature"])
            loss = (
                0.6 * feat
                + 0.75 * score_loss(s[None, :64], row["query_scores"][None, :64])
                + 0.25 * score_loss(s[None, 64:], row["query_scores"][None, 64:])
            )
            if not torch.isfinite(loss):
                raise FloatingPointError((epoch, row["name"]))
            group = min(
                args.accumulation, len(order) - (j // args.accumulation) * args.accumulation
            )
            weight = len(train) / (len(train_counts) * train_counts[row["dataset"]])
            (loss * weight / group).backward()
            losses.append(float(loss.detach()))
            if (j + 1) % args.accumulation == 0 or j + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        metrics = evaluate(model, full, val)
        value = metrics["objective"]
        if value < best - max(1e-5, best * 0.001):
            best = value
            stale = 0
            checkpoint(epoch)
        else:
            stale += 1
        scheduler.step(value)
        record = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            seconds=time.time() - stamp,
            learning_rates=[g["lr"] for g in opt.param_groups],
            **{k: v for k, v in metrics.items() if k != "records"},
        )
        history.append(record)
        save(out / "history.json", history)
        print("CONDITIONED_EPOCH", json.dumps(record), flush=True)
        if epoch >= 8 and stale >= 8:
            reason = "calibration_plateau"
            break
    ckpt = torch.load(out / "best.pt", map_location="cuda", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    final = evaluate(model, full, val)
    assert digest(parent) == parent_hash
    save(
        out / "complete.json",
        dict(
            complete=True,
            epochs=epoch,
            best_epoch=ckpt["epoch"],
            seconds=time.time() - started,
            stop_reason=reason,
            initial=initial,
            final=final,
            parent_unchanged=True,
            backbone_not_loaded_in_training=True,
            trained_kernel_sha256=digest(out / "best.pt"),
            script_sha256=digest(__file__),
            model_selection="Exact full-grid feature L1-derived scores on calibration trajectories",
        ),
    )
    print("CONDITIONED_COMPLETE", ckpt["epoch"], final["spearman"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=WORK / "labels")
    parser.add_argument("--parent", type=Path, default=ROOT / "weights/initialization.pt")
    parser.add_argument("--output", type=Path, default=WORK / "fit")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--memory-fraction", type=float, default=0.95)
    parser.add_argument(
        "--dry-run", action="store_true", help="Check the split and initialization without fitting"
    )
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.accumulation < 1
        or not 0 < args.memory_fraction <= 1
        or args.lr <= 0
    ):
        parser.error("Invalid training settings")
    expected = (ROOT / "splits/labels.txt").read_text(encoding="utf-8").splitlines()
    files = sorted(args.labels.glob("*/*_h*.pt"))
    actual = {path.relative_to(args.labels).as_posix() for path in files}
    if set(expected) != actual:
        parser.error(
            f"Label manifest mismatch: {len(set(expected) - actual)} missing, {len(actual - set(expected))} unexpected"
        )
    if args.dry_run:
        model = load_model(args.parent)
        print(f"{len(files)} records, {sum(p.numel() for p in model.parameters())} parameters")
        return
    fit(args, files)


if __name__ == "__main__":
    main()
