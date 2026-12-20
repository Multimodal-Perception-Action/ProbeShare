<h1 align="center">ProbeShare</h1>

<p align="center">
  <strong>Probing a Few, Sharing Across Many<br>for Fast World-Model Planning</strong>
</p>

<p align="center">
  <sub>Zejian&nbsp;Kang,&nbsp;Xiantao&nbsp;Lin, Zekai&nbsp;Chen,&nbsp;Boyang&nbsp;Shen, Mingyu&nbsp;Ma,&nbsp;Shengwen&nbsp;Zheng, Chengtai&nbsp;Guo,&nbsp;Xiangru&nbsp;Huang</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.24229"><img src="https://img.shields.io/badge/arXiv-2611.24229-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="arXiv 2611.24229" height="22"></a>&nbsp;<a href="#model-weights"><img src="https://img.shields.io/badge/PyTorch-Weights-2563EB?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch weights" height="22"></a>
  <a href="docs/evaluation.md"><img src="https://img.shields.io/badge/RoboCasa-Evaluation-0F766E?style=flat-square" alt="RoboCasa evaluation" height="22"></a>&nbsp;<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748B?style=flat-square" alt="MIT license" height="22"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#quick-start">Setup</a> ·
  <a href="docs/evaluation.md">Evaluate</a> ·
  <a href="docs/training.md">Train</a> ·
  <a href="#citation">Cite</a>
</p>

---

## Overview

At each planning step, a robot evaluates many action sequences from the same observation history. **ProbeShare** runs a frozen RoboJEPA predictor on a few representative sequences, or *probes*, then combines their predicted features to score every candidate against the goal image.

<p align="center">
  <a href="docs/method.png"><img src="docs/method.png" width="100%" alt="ProbeShare observes two camera views, rolls out representative actions with RoboJEPA, reconstructs candidate features and updates the CEM search."></a>
</p>

ProbeShare reuses probes across rounds of the cross-entropy method (CEM). It adds a probe when promising actions lie far from the current set and rebuilds the probe bank after each executed action.

<p align="center">
  <a href="docs/method.png">Full&nbsp;figure</a> ·
  <a href="https://arxiv.org/pdf/2611.24229">Paper&nbsp;PDF</a> ·
  <a href="probeshare/planner.py">Planner&nbsp;code</a>
</p>

## Results

On an NVIDIA A800, ProbeShare achieves a **43.8× to 128.9× speedup** over dense CEM across four RoboCasa tasks. Both planners score 1,024 candidates per round.

<p align="center">
  <picture>
    <source media="(max-width: 620px)" srcset="docs/planning-time-mobile.svg">
    <img src="docs/planning-time.svg" width="100%" alt="Episode planning speedups over dense CEM on an A800. Reach 97.4×, Object Reach with a mug 128.9×, Obstacle 43.8× and Push 48.1×.">
  </picture>
</p>

Times are per-episode means over [four paired starts per task](docs/evaluation.md#run-a-paired-comparison). Speedups use the unrounded means from [Table 1](https://arxiv.org/pdf/2611.24229#page=6).

<details>
<summary><strong>Planning times in seconds and measurement protocol</strong></summary>

| RoboCasa task | Dense CEM | ProbeShare | Speedup |
| --- | ---: | ---: | ---: |
| Reach | 1,402.1 s | 14.4 s | 97.4× |
| Object Reach (mug) | 1,390.3 s | 10.8 s | 128.9× |
| Obstacle | 24,941.7 s | 569.0 s | 43.8× |
| Push | 25,728.4 s | 535.4 s | 48.1× |

The timer includes sampling, world-model prediction, feature reconstruction, scoring and CEM updates. Image encoding, simulator execution and compilation warm-up are excluded. See the [timing protocol](docs/evaluation.md#timing-and-accuracy) and [paired comparison script](experiments/compare.py).

</details>

## Quick start

Run the planner on a CPU using Python 3.10 or later. The example combines the released action metric with a synthetic world model, so it needs no simulator or additional model downloads.

```bash
git clone https://github.com/Multimodal-Perception-Action/ProbeShare.git
cd ProbeShare
python -m pip install -e .
python -m examples.quickstart
```

The example scores 192 candidates over three CEM rounds. It prints the number of full rollouts and the planned translation alongside the target.

<details>
<summary><strong>Example output, GPU command and tests</strong></summary>

```text
Synthetic example with the trained action metric
Candidates scored: 192
Full rollouts: 13
Planned translation: [ 0.0484 -0.0175  0.0817]
Target translation:  [ 0.06 -0.03  0.09]
```

```bash
python -m examples.quickstart --device cuda
python -m unittest discover -s tests -v
```

See the [contribution guide](CONTRIBUTING.md) for code style and testing instructions.

</details>

## Use the planner

Create one `SharedPlanner` for each observation history and goal. The search calls `planner.score` in every round and returns the final mean action sequence.

```python
from probeshare import SharedPlanner, load_model, search
from examples.quickstart import ExampleWorld

metric = load_model("weights/action_response.pt", device="cpu")
world = ExampleWorld("cpu")
planner = SharedPlanner(
    world, metric, horizon=1, embodiment="franka_omron_state_delta"
)
plan = search(planner.score, horizon=1, seed=7, candidates=64, iterations=3)
command = plan["action"][0]
```

Each candidate has shape `[horizon, 7]` and contains three translation coordinates, three rotation coordinates and one gripper command. The RoboCasa search fixes rotation. The action metric uses 300 tokens from each of two cameras, with 1,664 channels per token. See the [minimal adapter](examples/quickstart.py) and the [RoboJEPA implementation](experiments/backend.py) for two examples.

## Model weights

These checkpoints store the same 537,336-parameter action metric at two stages of training. For planning, use **`action_response.pt`**.

| Checkpoint | Purpose |
| --- | --- |
| [`action_response.pt`](weights/action_response.pt) | Run ProbeShare and the closed-loop ablations |
| [`initialization.pt`](weights/initialization.pt) | Select training queries and initialize metric fitting |

The [model setup guide](docs/evaluation.md#model-weights) covers the frozen RoboJEPA predictor and V-JEPA 2.1 encoder. [SHA-256 checksums](weights/SHA256SUMS) are available for both ProbeShare checkpoints.

## Evaluation and training

- **[RoboCasa evaluation](docs/evaluation.md)** covers environment setup, paired episodes, ablations and same-action prediction errors.
- **[Metric training](docs/training.md)** covers the DROID and RoboCasa splits, frozen-teacher labels, optimization and checkpoint selection.

This command prints the settings for a paired start without loading the simulator or either external model.

```bash
python -m experiments.evaluate --task object-reach --start A --dry-run
```

## Citation

If you use ProbeShare in your research, please cite the [paper](https://arxiv.org/abs/2611.24229). The [citation file](CITATION.cff) also includes the software metadata.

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

## License

The [MIT license](LICENSE) covers the original ProbeShare implementation and both action-metric checkpoints. Third-party models, code, datasets and assets retain their [respective licenses and terms](THIRD_PARTY.md).
