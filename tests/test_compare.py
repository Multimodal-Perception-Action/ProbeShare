"""Tests for matched episode aggregation."""

import unittest

from experiments.compare import summarize


def episode(method, seed, seconds):
    return {
        "settings": dict(
            task="Reach",
            method=method,
            scene=8,
            seed=seed,
            first_only=False,
            audit=False,
            steps=5,
            batch=16 if method == "dense" else 8,
            compiled=True,
            candidates=1024,
        ),
        "device": "test",
        "complete": True,
        "initial": f"initial-{seed}",
        "goal": f"goal-{seed}",
        "planning_seconds": seconds,
        "metric": 0.5,
        "records": [{"seconds": seconds / 5, "first_population": str(seed)} for _ in range(5)],
    }


class ComparisonTests(unittest.TestCase):
    def test_ratio_of_means(self):
        reports = [
            episode("dense", 8, 10),
            episode("probeshare", 8, 2),
            episode("probeshare", 9, 3),
            episode("dense", 9, 30),
        ]
        task = summarize(reports)["Reach"]
        self.assertEqual(task["pairs"], 2)
        self.assertEqual(task["speedup"], 8)

    def test_reject_mismatched_inputs(self):
        for field in ["goal", "initial", "device", "first_population", "candidates", "audit"]:
            with self.subTest(field=field):
                dense, shared = episode("dense", 8, 12), episode("probeshare", 8, 3)
                if field == "first_population":
                    shared["records"][0][field] = "other"
                elif field in shared["settings"]:
                    shared["settings"][field] = True
                else:
                    shared[field] = "different"
                with self.assertRaises(ValueError):
                    summarize([dense, shared])

    def test_reject_partial_or_duplicate_episodes(self):
        dense, shared = episode("dense", 8, 12), episode("probeshare", 8, 3)
        for reports in ([dense], [dense, shared, shared], [dense, dict(shared, complete=False)]):
            with self.assertRaises(ValueError):
                summarize(reports)
