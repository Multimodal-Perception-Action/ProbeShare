"""Cross-entropy search with a shifted warm start and a fixed orientation."""

import numpy as np
import torch


def sample_actions(
    rng,
    torch_rng,
    mean,
    std,
    candidates=1024,
    draw_batch=16,
    use_gripper=False,
    maxnorm=0.3,
    maxgripper=0.3,
):
    batches = []
    horizon = len(mean)
    for lo in range(0, candidates, draw_batch):
        n = min(draw_batch, candidates - lo)
        steps = []
        for h in range(horizon):
            radius = rng.uniform(size=n)
            th1 = rng.uniform(size=n) * 2 * np.pi
            th2 = rng.uniform(size=n) * 2 * np.pi
            xyz = np.stack(
                [
                    radius * np.cos(th1) * np.cos(th2),
                    radius * np.cos(th1) * np.sin(th2),
                    radius * np.sin(th1),
                ],
                -1,
            )
            rotation = rng.normal(size=(n, 3))
            action = torch.cat(
                [torch.from_numpy(xyz).float(), torch.from_numpy(rotation).float()], -1
            )
            action = action * std[h, :6] + mean[h, :6]
            action[:, 3:6] = 0
            norm = action[:, :3].norm(dim=1, keepdim=True)
            action[:, :3] = torch.where(
                norm < maxnorm, action[:, :3], action[:, :3] / norm * maxnorm
            )
            grip = (
                (torch.randn((n, 1), generator=torch_rng) * std[h, 6:] + mean[h, 6:]).clamp(
                    -maxgripper, maxgripper
                )
                if use_gripper
                else torch.zeros(n, 1)
            )
            steps.append(torch.cat([action, grip], -1))
        batches.append(torch.stack(steps, 1))
    return torch.cat(batches)


def search(
    score,
    horizon,
    seed,
    iterations=15,
    candidates=1024,
    use_gripper=False,
    previous=None,
    elites=20,
):
    """Minimize a batched score and return the final CEM mean and first population."""
    if not (2 <= elites <= candidates) or horizon < 1 or iterations < 1:
        raise ValueError("Require positive horizon and iterations, and 2 <= elites <= candidates")
    rng = np.random.RandomState(seed)
    torch_rng = torch.Generator().manual_seed(seed)
    mean = torch.zeros(horizon, 7)
    if previous is not None:
        count = min(len(previous), horizon)
        mean[:count] = torch.as_tensor(previous[:count])
    std = torch.full((horizon, 7), 0.3)
    std[:, 3:6] = 0
    std[:, 6] = 0.25
    for iteration in range(iterations):
        actions = sample_actions(rng, torch_rng, mean, std, candidates, use_gripper=use_gripper)
        costs = torch.as_tensor(score(actions.numpy())).float().cpu()
        if costs.shape != (candidates,) or not torch.isfinite(costs).all():
            raise ValueError("Expected one finite cost per candidate")
        if iteration == 0:
            first = actions.numpy().copy()
        chosen = actions[(-costs).topk(elites).indices]
        if torch.any(costs != 0):
            mean = chosen.mean(0) * 0.85 + mean * 0.15
            new_std = chosen.std(0)
            std[:, :6] = new_std[:, :6] * 0.3 + std[:, :6] * 0.7
            std[:, 6:] = new_std[:, 6:] * 0.55 + std[:, 6:] * 0.45
    return dict(action=mean.numpy(), std=std.numpy(), first=first)
