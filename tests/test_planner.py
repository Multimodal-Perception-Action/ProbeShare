"""Check the invariants of a single observation-local bank on CPU."""

import unittest
from pathlib import Path

import numpy as np
import torch

from examples.quickstart import ExampleWorld
from probeshare import SharedPlanner, load_model, search
from probeshare.geometry import design, native_inputs

ROOT = Path(__file__).resolve().parents[1]


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.kernel = load_model(ROOT / "weights/action_response.pt")
        cls.embodiment = "franka_omron_state_delta"

    def setUp(self):
        self.world = ExampleWorld("cpu")

    def planner(self, h=1, **kwargs):
        return SharedPlanner(self.world, self.kernel, h, self.embodiment, **kwargs)

    def test_empty_and_nonfinite_actions_do_not_run_the_model(self):
        p = self.planner()
        for a in [np.empty((0, 1, 7)), np.zeros((2, 3, 7)), np.full((3, 1, 7), np.nan)]:
            with self.assertRaises(ValueError):
                p.score(a)
        self.assertEqual(self.world.calls, 0)

    def test_reuse_and_repeated_candidates(self):
        p = self.planner(append_probes=False)
        actions = np.zeros((6, 1, 7), np.float32)
        actions[:, 0, 0] = [0, 0.04, -0.04, 0.03, 0.04, 0]
        scores = p.score(actions)
        self.assertEqual(self.world.calls, 3)
        self.assertEqual(scores[1], scores[4])
        self.assertEqual(scores[0], scores[5])
        self.assertEqual(p.rounds[0]["unique"], 4)
        np.testing.assert_array_equal(p.score(actions[::-1]), scores[::-1])
        self.assertEqual(self.world.calls, 3)
        grids = p.predict(p.controls)
        torch.testing.assert_close(grids.flatten(1), p.features.float(), atol=0, rtol=0)

    def test_zero_population_and_duplicate_native_programs(self):
        p = self.planner()
        a = np.zeros((7, 1, 7), np.float32)
        a[-1, 0, 0] = -0.0
        scores = p.score(a)
        self.assertTrue(np.all(scores == scores[0]))
        self.assertEqual(self.world.calls, 1)

    def test_directional_reproduction_and_prefix(self):
        actions = np.zeros((16, 5, 7), np.float32)
        actions[:, :, :3] = np.random.default_rng(4).normal(0, 0.01, size=(16, 5, 3))
        probes, modes = design(actions)
        self.assertEqual(modes, 15)
        np.testing.assert_allclose(probes[1:16], -probes[16:])
        p = self.planner(5, append_probes=False, capture_prefix=True)
        p.score(actions)
        with torch.inference_mode():
            weights = p._weights(actions)
        np.testing.assert_allclose(weights.sum(1), 1, atol=1e-7)
        np.testing.assert_allclose(weights @ p.sites, native_inputs(self.world, actions), atol=2e-7)
        before = self.world.calls
        prediction = p.predict(actions[:2], first_step=True)
        self.assertEqual(self.world.calls, before)
        self.assertEqual(before, 31)
        ref = self.world.run(actions[:2, :1], full=True, terminal_only=True)["features"][
            :, 0
        ].float()
        torch.testing.assert_close(prediction, ref, atol=4e-4, rtol=0.02)

    def test_adaptive_rescoring_and_cem(self):
        p = self.planner()
        result = search(p.score, 1, seed=7, candidates=64, iterations=3)
        self.assertEqual(len(p.rounds), 3)
        self.assertEqual(self.world.calls, p.rounds[-1]["probes"])
        self.assertLess(self.world.calls, 64 * 3)
        self.assertGreater(sum(r["added"] for r in p.rounds), 0)
        self.assertTrue(all(0 <= r["added"] <= 4 for r in p.rounds))
        self.assertTrue(np.isfinite(result["action"]).all())
        self.assertTrue(np.all(result["action"][:, 3:] == 0))

    def test_native_equivalence_after_preprocessing(self):
        class ClippedWorld(ExampleWorld):
            def prepare_inputs(self, actions):
                return actions.clamp(-0.02, 0.02), torch.zeros_like(actions)

            def run(self, actions, **kwargs):
                return super().run(np.clip(actions, -0.04, 0.04), **kwargs)

        self.world = ClippedWorld("cpu")
        p = self.planner(append_probes=False)
        actions = np.zeros((4, 1, 7), np.float32)
        actions[:, 0, 0] = [0.1, 0.2, -0.1, -0.2]
        scores = p.score(actions)
        self.assertEqual(self.world.calls, 3)
        self.assertEqual(p.rounds[-1]["unique"], 2)
        np.testing.assert_array_equal(scores[::2], scores[1::2])


if __name__ == "__main__":
    unittest.main()
