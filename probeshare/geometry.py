"""Directional probes, local convex reconstruction and adaptive acquisition."""

import numpy as np
import torch
from scipy.spatial.distance import cdist


def direction_probes(actions):
    """DCT directions also work for a single, constant nonzero query."""
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 3 or not len(actions) or not actions.shape[1]:
        raise ValueError("Expected nonempty [population, horizon, action_dim]")
    if not np.isfinite(actions).all():
        raise ValueError("Nonfinite action")
    h = actions.shape[1]
    axes = np.flatnonzero(np.max(np.abs(actions), axis=(0, 1)) > 1e-6)
    time = np.arange(h) + 0.5
    result = []
    for mode in range(h):
        shape = np.cos(np.pi * mode * time / h)
        shape /= np.abs(shape).max()
        for axis in axes:
            amplitude = np.percentile(np.abs(actions[:, :, axis]), 85)
            if amplitude > 1e-5:
                p = np.zeros(actions.shape[1:], dtype=np.float32)
                p[:, axis] = shape * amplitude
                result.append(p)
    return np.asarray(result, dtype=np.float32).reshape(-1, *actions.shape[1:])


def design(actions):
    modes = direction_probes(actions)
    return np.concatenate((np.zeros_like(actions[:1]), modes, -modes)), len(modes)


def imagined_inputs(source, actions):
    repeat = source.action_repeat
    expanded = actions if repeat == 1 else (actions / repeat).repeat_interleave(repeat, dim=1)
    aa, ss = source.prepare_inputs(expanded)
    return aa, ss, repeat


def native_inputs(source, actions):
    raw = torch.as_tensor(actions, device=source.case["cur"].device, dtype=torch.float32)
    aa, ss, repeat = imagined_inputs(source, raw)
    assert aa.shape == ss.shape and aa.shape[1] == raw.shape[1] * repeat
    native = torch.cat((aa, ss), dim=-1).reshape(len(raw), -1)
    return native.detach().cpu().numpy()


def command_keys(raw):
    rows = np.asarray(raw, dtype=np.float32).copy()
    rows[rows == 0] = 0
    return [np.ascontiguousarray(r).tobytes() for r in rows]


def unique_native(programs):
    # Removing columns shared by every candidate leaves lexicographic order,
    # exact equality, multiplicity and the first representative unchanged.
    varying = np.ptp(programs, axis=0) > 0
    if not varying.any():
        return programs[:1], np.array([0]), np.zeros(len(programs), int), np.array([len(programs)])
    _, first, inverse, counts = np.unique(
        programs[:, varying], axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    return programs[first], first, inverse, counts


def simplex(rows):
    ordered = np.sort(rows, axis=1)[:, ::-1]
    threshold = (ordered.cumsum(1) - 1) / np.arange(1, ordered.shape[1] + 1)
    count = (ordered > threshold).sum(1).clip(min=1)
    return np.maximum(rows - threshold[np.arange(len(rows)), count - 1, None], 0.0)


def motion_weights(sites, queries):
    # Eliminate repeated/constant coordinates through an orthogonal projection.
    # The SVD bases the weights entirely on motions, with no outcome labels.
    s = np.asarray(sites, dtype=np.float64)
    q = np.asarray(queries, dtype=np.float64)
    active = (np.ptp(s, axis=0) > 0) | (np.ptp(q, axis=0) > 0) | (s[0] != q[0])
    s = s[:, active]
    q = q[:, active]
    if s.shape[1] == 0:
        return np.zeros((len(q), 1), int), np.ones((len(q), 1))
    center = s.mean(0)
    _, singular, basis = np.linalg.svd(s - center, full_matrices=False)
    used = singular > max(1e-10, singular[0] * 1e-8)
    if not used.any():
        return np.zeros((len(q), 1), int), np.ones((len(q), 1))
    s = (s - center) @ basis[used].T
    q = (q - center) @ basis[used].T
    distances = cdist(q, s, "sqeuclidean")
    indices = np.argsort(distances, axis=1, kind="stable")[:, : min(20, len(s))]
    d = np.take_along_axis(distances, indices, axis=1)
    prob = 1 / np.maximum(d, 1e-12)
    prob /= prob.sum(1, keepdims=True)
    offsets = s[indices] - q[:, None, :]
    gram = offsets @ offsets.transpose(0, 2, 1)
    # An inverse-distance preference resolves underdetermined reconstructions.
    ridge = 0.05 * np.maximum(d, 1e-12)
    rhs = ridge * prob
    ar = np.arange(gram.shape[1])
    gram[:, ar, ar] += ridge
    scale = np.abs(gram).sum(2).max(1).clip(min=1e-12)[:, None]
    current = prob.copy()
    extrapolated = current.copy()
    for j in range(32):
        gradient = np.einsum("nij,nj->ni", gram, extrapolated) - rhs
        update = simplex(extrapolated - gradient / scale)
        extrapolated = update + j / (j + 3) * (update - current)
        current = update
    hits = d[:, 0] < 1e-18
    current[hits] = 0.0
    current[hits, 0] = 1.0
    assert np.isfinite(current).all() and np.allclose(current.sum(1), 1)
    return indices, current


def geometric_weights(sites, unique):
    """Blend four inverse-distance neighbors with a convex fit to up to 20 probes."""
    active = (np.ptp(unique, axis=0) > 0) | (np.ptp(sites, axis=0) > 0) | (unique[0] != sites[0])
    dist = cdist(unique[:, active], sites[:, active], "sqeuclidean")
    ix = np.argsort(dist, axis=1, kind="stable")[:, : min(4, len(sites))]
    ds = np.take_along_axis(dist, ix, axis=1)
    a = 1 / np.maximum(ds, 1e-12)
    a /= a.sum(1, keepdims=True)
    exact = ds[:, 0] == 0
    a[exact] = 0.0
    a[exact, 0] = 1.0
    iy, b = motion_weights(sites, unique)
    result = np.zeros((len(unique), len(sites)), np.float64)
    np.put_along_axis(result, ix, 0.5 * a, axis=1)
    result[np.arange(len(unique))[:, None], iy] += 0.5 * b
    assert result.min() >= 0 and np.allclose(result.sum(1), 1)
    return result


class SecantGeometry:
    """Resolve input residuals along paired probe directions."""

    def __init__(self, zero, positive, negative):
        self.origin = np.asarray(zero, dtype=np.float64).reshape(-1)
        self.directions = (
            np.asarray(positive, dtype=np.float64) - np.asarray(negative, dtype=np.float64)
        ) * 0.5
        if not len(self.directions):
            self.dual = np.zeros((len(self.origin), 0), dtype=np.float64)
        else:
            # Relative cutoff only removes numerically unidentified directions.
            self.dual = np.linalg.pinv(self.directions, rcond=1e-6)

    def adjust(self, weights, native, sites, positive_indices, negative_indices):
        weights = np.asarray(weights, dtype=np.float64).copy()
        residual = np.asarray(native, dtype=np.float64) - weights @ np.asarray(
            sites, dtype=np.float64
        )
        delta = (residual @ self.dual) * 0.5
        for k, (p, m) in enumerate(zip(positive_indices, negative_indices)):
            if p != m:
                weights[:, p] += delta[:, k]
                weights[:, m] -= delta[:, k]
        if not np.isfinite(weights).all() or not np.allclose(weights.sum(1), 1.0, atol=1e-6):
            raise ArithmeticError("Invalid affine response coefficients")
        return weights


def path_coordinates(actions):
    path = np.cumsum(actions, axis=1, dtype=np.float64)
    return np.concatenate(
        (path[:, -1], path.reshape(len(path), -1) / np.sqrt(path.shape[1])), axis=1
    )


def representatives(ids, coords, sites):
    """Two medoids per group; ask again when the group is finer than local coverage."""
    x = coords[ids]
    dist = cdist(x, x, "sqeuclidean")
    medoid = int(dist.sum(1).argmin())
    second = int(dist[medoid].argmax())
    groups = dist[:, [medoid, second]].argmin(1)
    chosen = []
    for label in np.unique(groups):
        positions = np.flatnonzero(groups == label)
        local = dist[np.ix_(positions, positions)]
        center = int(local.sum(1).argmin())
        pos = positions[center]
        radius2 = local[center].mean()
        nearest = cdist(x[pos : pos + 1], sites, "sqeuclidean").min()
        if nearest > radius2:
            chosen.append(int(ids[pos]))
    return chosen
