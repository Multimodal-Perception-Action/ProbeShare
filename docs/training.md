# Training the action metric

ProbeShare fits a scene-conditioned metric from frozen RoboJEPA predictions. For evaluation alone, use `weights/action_response.pt`. The steps below start from `weights/initialization.pt` and reproduce the metric-fitting stage. Complete the [environment and weight setup](evaluation.md) first. The encoder runs in BF16. For a direct comparison, reuse the same encoded windows and teacher labels across training runs. Hardware and numerical kernels can affect the last digits of newly computed features.

## Prepare the trajectories

| Dataset | Training | Calibration | Split list |
| --- | ---: | ---: | --- |
| DROID | 128 | 32 | [Episode paths](../splits/droid.json) |
| RoboCasa pretraining | 96 | 24 | [Tasks, episodes and kitchen pairs](../splits/robocasa.json) |

Each trajectory supplies two windows. The DROID lists group demonstrations by room and recording date. In RoboCasa, a given layout and style pair belongs to one split. The selected training and calibration trajectories yield 1,228 and 321 horizon-specific records, respectively.

### DROID

Follow the [DROID download instructions](https://droid-dataset.github.io/droid/the-droid-dataset.html) for raw demonstrations. Use `gs://gresearch/robotics/droid_raw/1.0.1/` as the prefix for each relative `episode` path in `splits/droid.json`. For each selected episode, put its metadata JSON, `trajectory.h5` and camera MP4 files under `data/droid/raw/<episode>/`, preserving the `recordings/MP4/` hierarchy. Use a directory containing only the listed episodes.

```bash
python -m experiments.convert_droid
python -m experiments.encode droid --dry-run
python -m experiments.encode droid
```

The converter writes `data/droid/converted/`. The encoder checks the episode index, loads each window directly and saves the valid horizons for that clip.

### RoboCasa

Download the **human pretraining** demonstrations for the three tasks in the [RoboCasa dataset registry](https://github.com/robocasa/robocasa/blob/main/robocasa/utils/dataset_registry.py). Use the individual LeRobot episode archives for version 1.0.

```bash
python -m robocasa.scripts.download_datasets --tasks CoffeeSetupMug OpenDrawer PickPlaceCounterToCabinet --source human --split pretrain
```

Under `data/robocasa/<task>/`, place or symlink the extracted `lerobot` directory. The encoder reads `data/chunk-000/episode_*.parquet` and `videos/chunk-000/observation.images.<camera>/episode_*.mp4` relative to that directory. It uses the left and wrist cameras and two windows starting at 25% and 65% of the valid start range.

```bash
python -m experiments.encode robocasa --dry-run
python -m experiments.encode robocasa
```

## Generate labels and fit

The encoding stage writes 320 DROID windows and 240 RoboCasa windows under `work/encoded/`. Each window supplies a zero command, 64 support actions and 128 queries for the frozen predictor. The first 64 queries cover random motions. The other 64 concentrate on promising actions and their neighborhoods. The teacher retains a rank-16 response basis for each support size, 32 and 64.

```bash
python -m experiments.labels droid
python -m experiments.labels robocasa
python -m experiments.fit --dry-run
python -m experiments.fit
```

Encoding and label generation support `--shards N --shard I`, with `I` starting at zero. Complete every encoding shard before labeling its domain. Run each shard in its own process on an assigned GPU. The generated labels can occupy over 100 GiB. Keep each run's inputs, encoding and model version consistent when resuming.

The fit command compares files in `work/labels/` with the [label manifest](../splits/labels.txt) and loads the warm start. It fits the 537,336 parameters with AdamW, a base learning rate of 0.0003 and one tenth of that rate for the context branch. The two datasets receive equal aggregate weight. Calibration uses the full grid to select a checkpoint. The published run selected epoch 5 of 13.

Training uses a differentiable kernel readout to supervise the representation. Online planning uses the learned distances to adjust geometric weights and combines full probe grids. To run an evaluation with a newly trained metric, pass `--checkpoint work/fit/best.pt` to `experiments.evaluate`. Use a fresh `--output` directory for each fit.
