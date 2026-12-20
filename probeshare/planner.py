"""ProbeShare for one decision, with a reusable bank across CEM rounds."""

import numpy as np
import torch

from .geometry import (
    SecantGeometry,
    command_keys,
    design,
    geometric_weights,
    native_inputs,
    path_coordinates,
    representatives,
    unique_native,
)
from .model import MAX_H, summarize_case


class SharedPlanner:
    """Score [population, horizon, 7] actions for one fixed observation and goal.

    The supplied rollout adapter exposes a source with action preprocessing and
    an observation case. Its run() method returns measured feature grids. Build a
    new planner after each real action. See examples/quickstart.py for the API.
    """

    @torch.inference_mode()
    def __init__(
        self,
        teacher,
        kernel,
        horizon,
        embodiment,
        append_probes=True,
        *,
        learned_similarity=True,
        directional=True,
        capture_prefix=False,
    ):
        if not 1 <= horizon <= MAX_H:
            raise ValueError(f"Horizon must be in [1, {MAX_H}]")
        self.teacher = teacher
        self.adapter = teacher.source
        self.kernel = kernel
        self.horizon = horizon
        self.embodiment = embodiment
        self.append_probes = append_probes
        self.learned_similarity = learned_similarity
        self.directional = directional
        self.capture_prefix = capture_prefix
        self.context = kernel.context(summarize_case(teacher.case))
        self.goal = teacher.case["goal"].reshape(-1).float()
        self.sites = None
        self.site_index = {}
        self.embeddings = []
        self.rounds = []
        self.prefix_features = []
        self.centered = None

    def _actions(self, actions):
        raw = np.ascontiguousarray(actions, dtype=np.float32)
        if raw.ndim != 3 or len(raw) == 0 or raw.shape[1:] != (self.horizon, 7):
            raise ValueError(f"Expected a nonempty array of shape [N, {self.horizon}, 7]")
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite action")
        return raw

    def _vectors(self, actions):
        raw = torch.as_tensor(actions, device=self.context.device)[None]
        self.kernel.bind_embodiment(self.embodiment, getattr(self.adapter, "mode", "planning"))
        return (
            self.kernel.encode(raw, self.context, self.horizon - 1)[0]
            @ self.kernel.response_projection
        )

    def _measure(self, actions):
        """Run only new native programs, preserving indices for duplicate requests."""
        native = native_inputs(self.adapter, actions)
        lookup = self.site_index.copy()
        new, indices = [], []
        for index, key in enumerate(command_keys(native)):
            if key not in lookup:
                lookup[key] = len(lookup)
                new.append(index)
            indices.append(lookup[key])
        if new:
            controls = actions[new]
            trace = self.teacher.run(controls, full=True, terminal_only=not self.capture_prefix)[
                "features"
            ]
            measured = trace[:, -1].reshape(len(new), -1).to(torch.bfloat16)
            if measured.shape[1] != self.goal.numel():
                raise ValueError("Probe and goal grids must have the same size")
            if self.capture_prefix:
                self.prefix_features.append(trace[:, 0].reshape(len(new), -1).bfloat16().clone())
                measured = measured.clone()
            if self.learned_similarity:
                self.embeddings.append(self._vectors(controls))
            if self.sites is None:
                self.features = measured
                self.sites = native[new]
                self.controls = controls
            else:
                self.features = torch.cat([self.features, measured])
                self.sites = np.concatenate([self.sites, native[new]])
                self.controls = np.concatenate([self.controls, controls])
            self.site_index = lookup
        return np.asarray(indices), len(new)

    def _initialize(self, actions):
        tests, n = design(actions)
        modes = tests[1 : 1 + n]
        idx, count = self._measure(tests)
        self.plus, self.minus = idx[1 : 1 + n], idx[1 + n :]
        inputs = native_inputs(self.adapter, tests)
        self.geometry = SecantGeometry(inputs[0], inputs[1 : 1 + n], inputs[1 + n :])
        flat = modes.astype(np.float64).reshape(n, actions.shape[1] * actions.shape[2])
        self.raw_dual = (flat / np.square(flat).sum(1, keepdims=True)).T
        self.use_affine_coordinates = self.affine_matches(
            actions, native_inputs(self.adapter, actions)
        )
        return count

    def affine_matches(self, actions, native):
        raw = actions.reshape(len(actions), -1) @ self.raw_dual
        expected = self.geometry.origin + raw @ self.geometry.directions
        return np.allclose(native, expected, rtol=1e-5, atol=1e-6)

    def _weights(self, actions):
        native = native_inputs(self.adapter, actions)
        unique, first, inverse, _ = unique_native(native)
        weights = geometric_weights(self.sites, unique)
        if self.learned_similarity:
            dist = (
                torch.cdist(self._vectors(actions[first]), torch.cat(self.embeddings))
                .square()
                .cpu()
                .numpy()
            )
            scale = (weights * dist).sum(axis=1, keepdims=True)
            weights *= np.exp(-np.minimum(dist / np.maximum(scale, 1e-12), 40.0))
            weights /= weights.sum(axis=1, keepdims=True)
        weights = weights[np.asarray(inverse).reshape(-1)]
        if not self.directional:
            return weights
        if (
            self.use_affine_coordinates
            and self.affine_matches(actions, native)
            and self.affine_matches(self.controls, self.sites)
        ):
            # Preserve analytic coordinates when preprocessing is affine.
            query = actions.reshape(len(actions), -1) @ self.raw_dual
            known = self.controls.reshape(len(self.controls), -1) @ self.raw_dual
            delta = (query - weights @ known) * 0.5
            for k, (plus, minus) in enumerate(zip(self.plus, self.minus)):
                if plus != minus:
                    weights[:, plus] += delta[:, k]
                    weights[:, minus] -= delta[:, k]
            if not np.isfinite(weights).all() or not np.allclose(weights.sum(1), 1.0, atol=1e-6):
                raise ArithmeticError("Invalid affine response coefficients")
            return weights
        return self.geometry.adjust(weights, native, self.sites, self.plus, self.minus)

    def _reconstruct(self, weights, *, score_only, prefix=False):
        """Accumulate the goal distance in blocks without materializing all candidates."""
        bank = torch.cat(self.prefix_features) if prefix else self.features
        ref = bank[0].float()
        centered = None if prefix else self.centered
        start = len(centered) if centered is not None else 0
        if start < len(bank):
            new = torch.cat([(z.float() - ref).bfloat16() for z in bank[start:].split(4)])
            centered = torch.cat([centered, new]) if start else new
            if not prefix:
                self.centered = centered
        coeff = torch.as_tensor(weights, device=bank.device, dtype=torch.bfloat16)
        result = []
        for start in range(0, len(coeff), 32):
            w = weights[start : start + 32]
            delta = (coeff[start : start + 32] @ centered).float()
            z = (delta + (ref - self.goal)).abs().mean(1) if score_only else ref + delta
            # Exact measurements avoid an additional BF16 round trip.
            exact = (np.count_nonzero(w, axis=1) == 1) & (w.max(axis=1) == 1)
            if exact.any():
                dest = torch.as_tensor(np.flatnonzero(exact), device=bank.device)
                ids = torch.as_tensor(w[exact].argmax(1), device=bank.device)
                grid = bank[ids].float()
                z[dest] = (grid - self.goal).abs().mean(1) if score_only else grid
            result.append(z)
        output = torch.cat(result)
        if not torch.isfinite(output).all():
            raise FloatingPointError("Nonfinite shared prediction")
        return output

    def _augment(self, actions):
        """Cover promising but undersampled regions from two candidate shortlists."""
        weights = self._weights(actions)
        costs = self._reconstruct(weights, score_only=True).cpu().numpy()
        probe_costs = torch.cat(
            [(z.float() - self.goal).abs().mean(1) for z in self.features.split(8)]
        )
        auxiliary = weights @ probe_costs.cpu().numpy()
        coords = path_coordinates(actions)
        known = path_coordinates(self.controls)
        picks = []
        for values in (costs, auxiliary):
            order = np.argsort(values, kind="stable")[:20]
            picks.extend(representatives(order, coords, known))
        if not picks:
            return 0
        _, added = self._measure(actions[list(dict.fromkeys(picks))])
        return added

    @torch.inference_mode()
    def score(self, actions):
        """Score one CEM population, including any newly requested probes."""
        actions = self._actions(actions)
        initial = self._initialize(actions) if self.sites is None else 0
        added = self._augment(actions) if self.append_probes else 0
        _, first, inverse, _ = unique_native(native_inputs(self.adapter, actions))
        weights = self._weights(actions[first])
        cost = self._reconstruct(weights, score_only=True).cpu().numpy()
        self.rounds.append(
            dict(
                initial=initial,
                added=added,
                probes=len(self.sites),
                candidates=len(actions),
                unique=len(first),
            )
        )
        return cost[np.asarray(inverse).reshape(-1)]

    @torch.inference_mode()
    def predict(self, actions, *, first_step=False):
        """Read the current bank without acquiring additional probes."""
        if self.sites is None:
            raise RuntimeError("Score an initial population before calling predict()")
        if first_step and not self.capture_prefix:
            raise ValueError("Enable capture_prefix when building this planner")
        actions = self._actions(actions)
        _, first, inverse, _ = unique_native(native_inputs(self.adapter, actions))
        weights = self._weights(actions[first])
        grids = self._reconstruct(weights, score_only=False, prefix=first_step)
        return grids[np.asarray(inverse).reshape(-1)].reshape(len(actions), 600, 1664)
