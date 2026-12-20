# ProbeShare

**Probing a Few, Sharing Across Many for Fast World-Model Planning**

Zejian Kang, Xiantao Lin, Zekai Chen, Boyang Shen, Mingyu Ma, Shengwen Zheng, Chengtai Guo, and Xiangru Huang

[Paper](https://arxiv.org/abs/2611.24229) · [RoboCasa evaluation](docs/evaluation.md) · [Training](docs/training.md) · [MIT license](LICENSE)

ProbeShare speeds up visual planning by sharing world-model predictions across candidate action sequences. At each decision, all candidates share the same observation history. A small set of full rollouts measures how different motions affect that scene. ProbeShare combines their feature grids to estimate the outcome of each remaining candidate, then scores the estimate against the goal image.

![ProbeShare observes the scene, measures a few action sequences, combines their predicted features and updates the CEM search.](docs/method.png)

The planner reuses its probe bank across search rounds. When promising actions move beyond the region covered by the bank, it evaluates additional probes and rescores the candidates. Executing the first command changes the observation, so the next decision starts a new bank.

## Quick start

Run the following commands from a checkout with Python 3.10 or newer. The example uses the trained action metric and a synthetic rollout function. It runs on a CPU with no simulator or external checkpoints.

```bash
git clone https://github.com/Multimodal-Perception-Action/ProbeShare.git
cd ProbeShare
python -m pip install -e .
python -m examples.quickstart
python -m unittest discover -s tests -v
```

The example scores 192 candidates over three CEM rounds. It prints the number of full rollouts and the translation selected for a known target. To run the same example on a CUDA device, add `--device cuda`.

## Use the planner

Create one `SharedPlanner` for each observation history and goal. Pass its `score` method to your search routine. The included CEM implementation returns the final mean action sequence.

```python
from probeshare import SharedPlanner, load_model, search
from examples.quickstart import ExampleWorld

metric = load_model('weights/action_response.pt', device='cpu')
world = ExampleWorld('cpu')
planner = SharedPlanner(world, metric, horizon=1, embodiment='franka_omron_state_delta')
plan = search(planner.score, horizon=1, seed=7, candidates=64, iterations=3)
command = plan['action'][0]
```

Each candidate has shape `[horizon, 7]`, with three translation coordinates, three rotation coordinates and one gripper command. The RoboCasa search fixes rotation. The trained metric uses two camera views with 300 tokens each and 1,664 channels per token. See the [minimal adapter](examples/quickstart.py) and the [RoboJEPA implementation](experiments/backend.py).

## Paper results

Mean planning time per episode on an NVIDIA A800, with 1,024 candidates per round and four paired starts per task. These figures come from Table 1 of the [paper](https://arxiv.org/abs/2611.24229). Speedups use the unrounded mean times.

| RoboCasa task | Dense CEM | ProbeShare | Speedup |
| --- | ---: | ---: | ---: |
| Reach | 1,402.1 s | 14.4 s | 97.4× |
| Object Reach (mug) | 1,390.3 s | 10.8 s | 128.9× |
| Obstacle | 24,941.7 s | 569.0 s | 43.8× |
| Push | 25,728.4 s | 535.4 s | 48.1× |

The [evaluation guide](docs/evaluation.md) covers the four tasks, dense CEM, the probe and weighting ablations, and same-action prediction errors. The [training guide](docs/training.md) covers the trajectory splits, frozen-teacher labels and metric fitting.

## Model files

The repository includes the [trained action metric](weights/action_response.pt) and its [warm start](weights/initialization.pt). Each contains 537,336 parameters. The setup instructions link to the official RoboJEPA and V-JEPA 2.1 sources and weights. See [third-party notices](THIRD_PARTY.md) for their terms.

## Contributing

The [contribution guide](CONTRIBUTING.md) covers testing, code style and reporting reproducible results.

## License

The [MIT license](LICENSE) covers the original ProbeShare implementation and the accompanying action-metric checkpoints. The external models, code, datasets and assets follow their [respective terms](THIRD_PARTY.md).

## Citation

```bibtex
@article{kang2026probeshare,
  title = {{ProbeShare}: Probing a Few, Sharing Across Many for Fast World-Model Planning},
  author = {Kang, Zejian and Lin, Xiantao and Chen, Zekai and Shen, Boyang and
            Ma, Mingyu and Zheng, Shengwen and Guo, Chengtai and Huang, Xiangru},
  journal = {arXiv preprint arXiv:2611.24229},
  year = {2026},
  url = {https://arxiv.org/abs/2611.24229}
}
```
