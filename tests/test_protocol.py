"""Regression checks for the paper protocol, checkpoints and training readout."""

import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.evaluate import TASKS, metric, paper_start, profile
from experiments.fit import feature_loss, predict_compact, score_loss
from probeshare import load_model

ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    def test_paper_starts(self):
        for task in TASKS:
            seeds = (13, 14) if task == "object-reach" else (8, 9)
            self.assertEqual(
                [paper_start(task, key) for key in "ABCD"],
                [(scene, seed) for scene in (8, 9) for seed in seeds],
            )

    def test_pairing_profiles(self):
        self.assertEqual(set(TASKS), {"reach", "object-reach", "obstacle", "push"})
        for task in TASKS.values():
            args = SimpleNamespace(
                task=task,
                scene=8,
                seed=8,
                method="probeshare",
                rounds=[15, 10],
                first_only=False,
                candidates=1024,
                eager=False,
                attention="sdpa",
                audit=False,
            )
            shared = profile(args)
            args.method = "dense"
            dense = profile(args)
            for key in [
                "scene",
                "seed",
                "candidates",
                "elites",
                "iterations",
                "horizon",
                "steps",
                "repeat",
                "object",
            ]:
                self.assertEqual(shared[key], dense[key])
            self.assertEqual((shared["batch"], dense["batch"]), (8, 16))
            self.assertEqual(shared["object"], "mug" if task == "ObjectReach" else None)
            long = task in {"ObstacleReach", "ObjectPush"}
            self.assertEqual((shared["horizon"], shared["steps"]), (5, 18) if long else (1, 5))

    def test_task_scores(self):
        rows = [
            dict(reward=0.25, distance=0.3, start_distance=0.3),
            dict(reward=0.75, distance=0.2, start_distance=0.3),
        ]
        self.assertEqual(metric("Reach", rows), 0.5)
        self.assertEqual(metric("ObjectReach", rows), 0.5)
        self.assertEqual(metric("ObstacleReach", rows), 0.75)
        self.assertEqual(metric("ObjectPush", rows), 1.0)
        self.assertEqual(metric("ObjectPush", rows[:1]), 0.0)

    def test_splits(self):
        for domain, counts in [("droid", (128, 32)), ("robocasa", (96, 24))]:
            rows = json.loads((ROOT / "splits" / (domain + ".json")).read_text())
            train, calibration = [
                [r for r in rows if r["split"] == s] for s in ("train", "calibration")
            ]
            self.assertEqual((len(train), len(calibration)), counts)
            key = "scene" if domain == "robocasa" else "episode"
            self.assertTrue({r[key] for r in train}.isdisjoint(r[key] for r in calibration))
        labels = (ROOT / "splits/labels.txt").read_text().splitlines()
        self.assertEqual(len(labels), 1549)
        self.assertEqual(len(set(labels)), len(labels))

    def test_both_checkpoints(self):
        for line in (ROOT / "weights/SHA256SUMS").read_text().splitlines():
            expected, name = line.split()
            path = ROOT / "weights" / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
            model = load_model(path)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 537336)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))

    def test_training_gradients(self):
        torch.manual_seed(4)
        torch.set_num_threads(2)
        model = load_model(ROOT / "weights/initialization.pt").requires_grad_(True)
        row = dict(
            embodiment="franka_omron_state_delta",
            teacher_mode="planning",
            horizon=5,
            context=torch.randn(6663),
            actions=torch.randn(193, 5, 7) * 0.03,
            query_ids=torch.arange(65, 193),
            reference_feature=torch.randn(64),
            reference_score_coordinates=torch.randn(64),
            goal_score_coordinates=torch.randn(64),
            reference_score=torch.tensor(0.5),
            bases={
                32: dict(
                    selected=torch.arange(32),
                    coefficients=torch.randn(32, 16),
                    feature_basis=torch.randn(16, 64).bfloat16(),
                    score_basis=torch.randn(16, 64).bfloat16(),
                )
            },
        )
        pred, cost = predict_compact(model, row, 32)
        loss = feature_loss(pred, torch.randn_like(pred), row["reference_feature"]) + score_loss(
            cost[None], torch.rand(1, 128)
        )
        loss.backward()
        for param in (
            model.response_projection,
            model.context[1].weight,
            model.horizon_up,
            model.log_width,
        ):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
