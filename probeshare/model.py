"""Scene-conditioned metric shared by kernel fitting and online probe weighting."""

import math
from pathlib import Path

import torch
from torch import nn

DIM = 1664
CONTEXT_DIM = 4 * DIM + 7
MAX_H = 10
PER_STEP = 20


def summarize_case(case):
    cur = case["cur"].reshape(1, 2, 300, DIM).float()
    prev = case["prev"].reshape_as(cur).float()
    return torch.cat(
        [cur.mean(2).flatten(1), (cur - prev).mean(2).flatten(1), case["state"].float()], 1
    )


def motion_embedding(actions, t):
    a = actions[..., : t + 1, :]
    scales = a.new_tensor([0.05, 0.05, 0.05, 0.10, 0.10, 0.10, 0.25])
    raw = a / scales
    angles = a[..., 3:6]
    cx, cy, cz = angles.cos().unbind(-1)
    sx, sy, sz = angles.sin().unbind(-1)
    # Rz @ Ry @ Rx: the same xyz Euler convention as the frozen teacher.
    r = torch.stack(
        [
            cz * cy,
            cz * sy * sx - sz * cx,
            cz * sy * cx + sz * sx,
            sz * cy,
            sz * sy * sx + cz * cx,
            sz * sy * cx - cz * sx,
            -sy,
            cy * sx,
            cy * cx,
        ],
        -1,
    ).reshape(*a.shape[:-1], 3, 3)
    eye = torch.eye(3, device=a.device, dtype=a.dtype)
    running = eye.expand(*a.shape[:-2], 3, 3)
    rotations = []
    for k in range(t + 1):
        running = r[..., k, :, :] @ running
        rotations.append((running - eye).flatten(-2))
    rotation = torch.stack(rotations, -2) / (0.10 * math.sqrt(t + 1))
    xyz = raw[..., :3].cumsum(-2) / math.sqrt(t + 1)
    grip = raw[..., 6:7].cumsum(-2) / math.sqrt(t + 1)
    x = torch.cat([raw, xyz, rotation, grip], -1)
    return torch.nn.functional.pad(x, (0, 0, 0, MAX_H - t - 1)).flatten(-2)


class MetricKernel(nn.Module):
    """Encode a seven-dimensional command sequence in its observation context.

    The online planner uses distances after the projection. Offline fitting also
    uses the Matérn kernel and the learned bandwidth and ridge parameters.
    """

    architecture = "native_metric_kernel_v3"

    def __init__(self, score_mode="features", active_horizons=(1, 5, 9), width=64, rank=8):
        super().__init__()
        self.score_mode = score_mode
        self.active_horizons = tuple(active_horizons)
        self.head_index = {1: 0, 5: 1, 9: 2}
        self.bind_embodiment("droid")
        self.context = nn.Sequential(
            nn.LayerNorm(CONTEXT_DIM),
            nn.Linear(CONTEXT_DIM, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.metric = nn.Linear(width, MAX_H * PER_STEP)
        self.warp = nn.Sequential(
            nn.Linear(MAX_H * PER_STEP + width, width), nn.SiLU(), nn.Linear(width, 32)
        )
        self.log_width = nn.Parameter(torch.zeros(MAX_H))
        self.log_ridge = nn.Parameter(torch.full((MAX_H,), math.log(0.01)))
        self.horizon_down = nn.Parameter(torch.randn(3, width, rank) * 0.02)
        self.horizon_up = nn.Parameter(torch.zeros(3, rank, MAX_H * PER_STEP))
        self.horizon_bias = nn.Parameter(torch.zeros(3, MAX_H * PER_STEP))
        self.horizon_context = nn.Parameter(torch.zeros(3, width))
        self.horizon_width = nn.Parameter(torch.zeros(3))
        self.horizon_ridge = nn.Parameter(torch.zeros(3))
        self.embodiment_context = nn.Parameter(torch.zeros(4, width))
        self.embodiment_width = nn.Parameter(torch.zeros(4, MAX_H))
        self.embodiment_ridge = nn.Parameter(torch.zeros(4, MAX_H))
        self.response_projection = nn.Parameter(torch.eye(MAX_H * PER_STEP + 32))

    def bind_embodiment(self, embodiment, teacher_mode="planning"):
        self.embodiment = embodiment
        self.teacher_mode = teacher_mode
        return self

    def coordinates(self, actions):
        if self.embodiment != "franka_omron":
            return actions
        # Official to_canonical12_from_droid7 clips xyz/.05 and binarizes
        # gripper at .5. RoboCasa's current planner contract has zero rotation.
        # Preserve metric scale for warm-starting the previous learned metric.
        xyz = actions[..., :3].clamp(-0.05, 0.05)
        rotation = actions[..., 3:6]
        grip = (actions[..., 6:7] >= 0.5).to(actions.dtype) * 0.25
        return torch.cat((xyz, rotation, grip), -1)

    @property
    def mode_index(self):
        return {"franka_omron": 2, "franka_omron_state_delta": 3}.get(
            self.embodiment, int(self.teacher_mode == "recorded")
        )

    def _encode_coordinates(self, actions, context, t):
        x = motion_embedding(actions, t)
        h = t + 1
        logits = self.metric(context)
        if h in self.active_horizons:
            j = self.head_index[h]
            delta = (context @ self.horizon_down[j]) @ self.horizon_up[j] + self.horizon_bias[j]
            logits = logits + delta
            context = context + self.horizon_context[j]
        scale = (2.5 * torch.tanh(logits)).exp()
        expanded = context[:, None].expand(-1, x.shape[1], -1)
        warp = self.warp(torch.cat([x, expanded], -1))
        zero = self.warp(torch.cat([torch.zeros_like(x[:, :1]), context[:, None]], -1))
        return torch.cat([x * scale[:, None], 0.25 * (warp - zero)], -1)

    def encode(self, actions, context, t):
        """Return an embedding at step t (zero based) for each candidate."""
        context = context + self.embodiment_context[self.mode_index]
        return self._encode_coordinates(self.coordinates(actions), context, t)

    @staticmethod
    def _matern(x, y, scale):
        distance = (5 * torch.cdist(x, y).square() / scale[:, None, None]).clamp_min(1e-12).sqrt()
        return (1 + distance + distance.square() / 3) * torch.exp(-distance)

    def kernel(self, x, y, scale):
        x = x @ self.response_projection
        y = y @ self.response_projection
        zero = torch.zeros_like(x[:, :1])
        # Conditioning at zero makes the predicted response there exactly zero.
        return self._matern(x, y, scale) - self._matern(x, zero, scale) @ self._matern(
            zero, y, scale
        )

    def setup(self, support, context, t):
        canonical = self.coordinates(support)
        context = context + self.embodiment_context[self.mode_index]
        x = self._encode_coordinates(canonical, context, t)
        raw = motion_embedding(canonical, t)
        mask = ~torch.eye(support.shape[1], device=support.device, dtype=torch.bool)
        scale = torch.cdist(raw, raw).square()[:, mask].median(-1).values.clamp_min(1e-5)
        width = self.log_width[t] + self.embodiment_width[self.mode_index, t]
        ridge = self.log_ridge[t] + self.embodiment_ridge[self.mode_index, t]
        if t + 1 in self.active_horizons:
            j = self.head_index[t + 1]
            width = width + self.horizon_width[j]
            ridge = ridge + self.horizon_ridge[j]
        scale = scale * (3 * torch.tanh(width / 3)).exp()
        sy = (
            self.kernel(x, x, scale)
            + ridge.exp().clamp(1e-5, 0.2) * torch.eye(x.shape[1], device=x.device)[None]
        )
        return x, scale, sy


def load_model(path: str | Path, device="cpu"):
    """Load a ProbeShare checkpoint, validating its architecture and tensor shapes."""
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["architecture"] != MetricKernel.architecture:
        raise ValueError("Expected a ProbeShare metric checkpoint")
    model = MetricKernel(record["score_mode"], record["active_horizons"])
    model.load_state_dict(record["state_dict"], strict=True)
    return model.to(device).eval().requires_grad_(False)
