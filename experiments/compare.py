"""Pair complete dense and ProbeShare episodes and summarize each task."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def summarize(reports):
    """Check input equivalence before computing ratios of mean planning times."""
    pairs = defaultdict(dict)
    profiles = {}
    for report in reports:
        cfg = report["settings"]
        task, method = cfg["task"], cfg["method"]
        key = (task, cfg["scene"], cfg["seed"])
        if method not in ("dense", "probeshare") or method in pairs[key]:
            raise ValueError(f"Unexpected or duplicate method {method} for {key}")
        if not report["complete"] or cfg["first_only"] or cfg["audit"]:
            raise ValueError(f"Use complete timing episodes for {key}")
        rows = report["records"]
        if not rows or len(rows) != cfg["steps"]:
            raise ValueError(f"Incorrect number of executed actions for {key}")
        if not math.isfinite(report["metric"]) or not all(
            math.isfinite(r["seconds"]) and r["seconds"] > 0 for r in rows
        ):
            raise ValueError(f"Invalid score or timing for {key}")
        if not math.isclose(sum(r["seconds"] for r in rows), report["planning_seconds"]):
            raise ValueError(f"Inconsistent planning time for {key}")
        # Search settings and the GPU model must match. Execution batches and
        # compilation policies can differ between methods, as in the paper.
        profile = {
            k: v
            for k, v in cfg.items()
            if k not in ("method", "scene", "seed", "batch", "compiled")
        }
        profile["device"] = report["device"]
        execution = (cfg["compiled"], cfg["batch"], report.get("metric_sha256"))
        for name, value in [(task, profile), ((task, method), execution)]:
            if profiles.setdefault(name, value) != value:
                raise ValueError(f"Mixed evaluation settings for {name}")
        pairs[key][method] = report

    if not pairs:
        raise ValueError("Provide at least one pair")
    groups = defaultdict(list)
    for key, pair in sorted(pairs.items()):
        if len(pair) != 2:
            raise ValueError(f"Missing method for {key}")
        dense, shared = pair["dense"], pair["probeshare"]
        for field in ("initial", "goal"):
            if dense[field] != shared[field]:
                raise ValueError(f"Different {field} observations for {key}")
        if dense["records"][0]["first_population"] != shared["records"][0]["first_population"]:
            raise ValueError(f"Different first candidate populations for {key}")
        groups[key[0]].append(pair)

    results = {}
    for task, group in groups.items():
        times = {m: fmean(p[m]["planning_seconds"] for p in group) for m in ("dense", "probeshare")}
        results[task] = {
            "pairs": len(group),
            "mean_episode_seconds": times,
            "speedup": times["dense"] / times["probeshare"],
            "mean_task_score": {m: fmean(p[m]["metric"] for p in group) for m in times},
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(json.loads(f.read_text()) for f in args.episodes), indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
