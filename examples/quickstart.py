"""Exercise the real metric and planner with a small deterministic rollout function."""

import argparse
from pathlib import Path

import torch

from probeshare import SharedPlanner, load_model, search


class ExampleWorld:
    """Two synthetic camera views with a known linear action response."""

    action_repeat = 2

    def __init__(self, device):
        self.source = self
        self.calls = 0
        self.basis = torch.eye(3, device=device).repeat(200, 1)
        current = torch.zeros(1, 600, 1664, device=device)
        target = torch.tensor([0.06, -0.03, 0.09], device=device)
        self.case = dict(
            prev=current,
            cur=current,
            state=torch.zeros(1, 7, device=device),
            goal=(self.basis @ target)[None, :, None].expand_as(current),
        )

    def prepare_inputs(self, actions):
        return actions, torch.zeros_like(actions)

    def run(self, actions, *, full, terminal_only):
        self.calls += len(actions)
        raw = torch.as_tensor(actions, device=self.basis.device)
        position = raw[:, :, :3].cumsum(1)
        if terminal_only:
            position = position[:, -1:]
        grids = (position @ self.basis.T).unsqueeze(-1).expand(-1, -1, -1, 1664)
        return {"features": grids.to(torch.bfloat16)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = Path(__file__).resolve().parents[1] / "weights/action_response.pt"
    metric = load_model(checkpoint, args.device)
    world = ExampleWorld(args.device)
    planner = SharedPlanner(world, metric, horizon=1, embodiment="franka_omron_state_delta")
    plan = search(planner.score, horizon=1, seed=7, iterations=3, candidates=64)
    print("Synthetic example with the trained action metric")
    print("Candidates scored:", sum(row["candidates"] for row in planner.rounds))
    print("Full rollouts:", world.calls)
    print("Planned translation:", plan["action"][0, :3].round(4))
    print("Target translation:  [ 0.06 -0.03  0.09]")


if __name__ == "__main__":
    main()
