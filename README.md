<h1 align="center">ProbeShare</h1>

<p align="center">
  <strong>Probing a Few, Sharing Across Many<br>for Fast World-Model Planning</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.24229"><img src="https://img.shields.io/badge/arXiv-2611.24229-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="arXiv 2611.24229" height="24"></a>
  <a href="#download-models"><img src="https://img.shields.io/badge/PyTorch-Weights-2563EB?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch weights" height="24"></a>
  <a href="docs/evaluation.md"><img src="https://img.shields.io/badge/RoboCasa-Evaluation-0F766E?style=flat-square" alt="RoboCasa evaluation" height="24"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748B?style=flat-square" alt="MIT license" height="24"></a>
</p>

<p align="center">
  <a href="#installation">Get&nbsp;started</a>&nbsp;·&nbsp;<a href="#run-the-planner">Plan</a>&nbsp;·&nbsp;<a href="#evaluate-on-robocasa">Evaluate</a>
  &emsp;
  <a href="docs/training.md">Train</a>&nbsp;·&nbsp;<a href="https://arxiv.org/pdf/2611.24229">Paper&nbsp;PDF</a>&nbsp;·&nbsp;<a href="#citation">Cite</a>
</p>

---

## Overview

ProbeShare accelerates visual planning by exploiting the observation history shared by all candidate action sequences. It runs the frozen RoboJEPA predictor on a few representative sequences, or *probes*, then combines their predicted features to score each candidate against the goal image.

<p align="center">
  <a href="docs/method.png"><img src="docs/method.png" width="100%" alt="ProbeShare observes two camera views, rolls out representative actions with RoboJEPA, reconstructs candidate features and updates the CEM search."></a>
</p>

The planner reuses probes across rounds of the cross-entropy method (CEM). When promising candidates lie far from existing probes, it adds a probe and updates their scores. After the robot executes the first action, ProbeShare builds a new bank for the next observation.

<p align="center">
  <a href="https://arxiv.org/pdf/2611.24229#page=3">Method details</a> &nbsp;·&nbsp;
  <a href="docs/method.png">High-resolution figure</a>
</p>

## RoboCasa demonstrations

<p align="center">
  <a href="media/ProbeShare_Demo.mp4"><img src="media/demo.gif" alt="Dense CEM and ProbeShare move a mug toward the same goal in a simulated five-action Object Reach episode." width="100%"></a>
</p>

The preview synchronizes the two planners by action step and omits the wait between actions. The full video covers four simulated tasks and includes an Obstacle comparison at similar planning budgets. [Download MP4](media/ProbeShare_Demo.mp4?raw=true) (57 s, 5.2 MB).

## Installation

The CPU example requires Python 3.10 or later. Run these commands in a fresh environment.

```bash
git clone https://github.com/Multimodal-Perception-Action/ProbeShare.git
cd ProbeShare
python -m pip install -e .
```

You can now [run the planner](#run-the-planner) on a CPU. For RoboCasa evaluation and training, follow the [Linux and CUDA setup](docs/evaluation.md#install-the-research-environment) to install the pinned RoboJEPA and V-JEPA 2.1 sources, simulator and assets.

## Download models

The repository includes two checkpoints of the same 537,336-parameter action metric. The CPU example uses `action_response.pt` and requires no additional downloads.

| Checkpoint | Purpose |
| --- | --- |
| [`action_response.pt`](weights/action_response.pt) | Run ProbeShare and the closed-loop ablations |
| [`initialization.pt`](weights/initialization.pt) | Select training queries and initialize metric fitting |

For RoboCasa, download the frozen RoboJEPA 1B predictor and V-JEPA 2.1 encoder from their official sources.

```bash
python -m experiments.weights download checkpoints
python -m experiments.weights verify checkpoints
```

Allow about 42 GB for the predictor, encoder archive and extracted encoder. The helper verifies the predictor checksum and the encoder tensors. See [model setup and offline use](docs/evaluation.md#model-weights) and [ProbeShare checksums](weights/SHA256SUMS).

## Run the planner

### Try the CPU example

```bash
python -m examples.quickstart
```

The example uses the trained action metric and a synthetic world model. It scores 64 candidates in each of three CEM rounds and compares the planned translation with a known target.

<details>
<summary><strong>Example output</strong></summary>

```text
Synthetic example with the trained action metric
Candidates scored: 192
Full rollouts: 13
Planned translation: [ 0.0484 -0.0175  0.0817]
Target translation:  [ 0.06 -0.03  0.09]
```

</details>

To run the same example on an NVIDIA GPU, add `--device cuda`.

### Use the Python API

Create one `SharedPlanner` per observation history and goal. The search calls `planner.score` each round and returns the final mean action sequence. The robot executes its first command.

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

Each candidate has shape `[horizon, 7]`, with three translation coordinates, three rotation coordinates and one gripper command. The RoboCasa search fixes rotation. The action metric uses two camera views with 300 tokens each and 1,664 channels per token.

[Planner implementation](probeshare/planner.py) · [Minimal adapter](examples/quickstart.py) · [RoboJEPA adapter](experiments/backend.py)

## Evaluate on RoboCasa

### Compare two planners from the same start

Inspect the settings for Object Reach before loading the simulator or the external models.

```bash
python -m experiments.evaluate --task object-reach --start A --dry-run
```

After [setting the CUDA and EGL devices](docs/evaluation.md#run-a-paired-comparison), run ProbeShare and dense CEM on the same mug task and compare their episode records.

```bash
python -m experiments.evaluate --task object-reach --start A \
  --method probeshare --output work/probeshare-A.json
python -m experiments.evaluate --task object-reach --start A \
  --method dense --output work/dense-A.json
python -m experiments.compare work/dense-A.json work/probeshare-A.json
```

Use a new output path for each run. The comparison checks the initial observation, goal and first candidate population before computing the ratio of mean episode planning times. See the [paired starts and Object Reach selection criteria](docs/evaluation.md#run-a-paired-comparison).

<details>
<summary><strong>Tasks and evaluation options</strong></summary>

| Task | Command-line argument | Executed actions | Score |
| --- | --- | ---: | --- |
| Reach | `reach` | 5 | Mean end-effector progress |
| Object Reach | `object-reach` | 5 | Mean progress of the held mug |
| Obstacle | `obstacle` | 18 | Terminal end-effector progress |
| Push | `push` | 18 | Whether the flour bag ends closer to its goal |

- `--start A` through `--start D` select the [four paired starts](splits/evaluation.json) for each task. Use `--scene ID --seed N` to specify a custom start.
- `--first-only --rounds 2 2 --candidates 64 --eager` runs a single decision with a reduced search budget.
- `--audit` measures next-step prediction errors on the executed actions. Run it separately from timing comparisons.

The [evaluation guide](docs/evaluation.md) describes the metrics, timing protocol, ablations and cross-machine reproducibility.

</details>

### Planning time

On an NVIDIA A800, ProbeShare achieves a **43.8× to 128.9× speedup** over dense CEM across four RoboCasa tasks. Both planners score 1,024 candidates per round.

<p align="center">
  <picture>
    <source media="(max-width: 620px)" srcset="docs/planning-time-mobile.svg">
    <img src="docs/planning-time.svg" width="100%" alt="Episode planning speedups over dense CEM on an A800. Reach 97.4×, Object Reach with a mug 128.9×, Obstacle 43.8× and Push 48.1×.">
  </picture>
</p>

The chart reports mean planning time per episode over four paired starts per task. Speedups use the unrounded means from [Table 1](https://arxiv.org/pdf/2611.24229#page=6).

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

## Training and data

The [training guide](docs/training.md) covers trajectory preparation, frozen-teacher predictions, metric fitting and checkpoint selection. Obtain the original demonstrations from the dataset providers. The repository includes split lists and a [manifest of 1,549 teacher-label records](splits/labels.txt).

| Dataset | Training trajectories | Calibration trajectories |
| --- | ---: | ---: |
| [DROID](splits/droid.json) | 128 | 32 |
| [RoboCasa](splits/robocasa.json) | 96 | 24 |

Once the encoded windows and teacher labels are ready, check the manifest and fit the action metric.

```bash
python -m experiments.fit --dry-run
python -m experiments.fit
```

To evaluate the selected checkpoint, pass `--checkpoint work/fit/best.pt` to `experiments.evaluate`.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests run on CPU. See the [contribution guide](CONTRIBUTING.md) for code style and testing instructions.

## Citation

If you use ProbeShare in your research, please cite the [paper](https://arxiv.org/abs/2611.24229). [Download BibTeX](CITATION.bib) · [Software citation](CITATION.cff)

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
