# Closed-loop evaluation

Run the commands below from the repository root. The simulator path targets Linux, a CUDA GPU with BF16 support, EGL, Git, curl and Conda. For a CPU walkthrough, run `python -m examples.quickstart` as described in the [README](../README.md).

## Install the research environment

The original experiments used Python 3.11, NumPy 2.2.5, SciPy 1.15.3, PyTorch 2.7.1 with CUDA 12.8, torchvision 0.22.1, RoboCasa 1.0.1, robosuite 1.5.2 and MuJoCo 3.3.1. The following checkouts pin the code used by the planner.

```bash
mkdir -p vendor
git clone https://github.com/facebookresearch/robo_jepa.git vendor/robo_jepa
git -C vendor/robo_jepa checkout --detach f93106f5f4a451fd526d51778aa8ab7c852eb824
git clone https://github.com/facebookresearch/vjepa2.git vendor/vjepa2
git -C vendor/vjepa2 checkout --detach 204698b45b3712590f06245fbfba32d3be539812
```

Use the [upstream environment](https://github.com/facebookresearch/robo_jepa/blob/f93106f5f4a451fd526d51778aa8ab7c852eb824/environment.yml) with the CUDA wheel index and build tags used for the paper. The encoder and predictor run directly in feature space.

```bash
mkdir -p work
sed 's/cu126/cu128/g' vendor/robo_jepa/environment.yml > work/environment.yml
conda env create -n probeshare -f work/environment.yml
conda activate probeshare
python -m pip install --no-deps -e .
python -m robocasa.scripts.setup_macros
python -m robosuite.scripts.setup_macros
python -m robocasa.scripts.download_kitchen_assets
```

### Model weights

The download helper retrieves the official predictor (4.1 GB) and V-JEPA archive (30.2 GB), then extracts the target encoder (7.4 GB). Allow about 42 GB for these files in addition to the simulator assets and environment. To use an existing download, place the official files in `checkpoints/` and replace `download` with `prepare`.

```bash
python -m experiments.weights urls
python -m experiments.weights download checkpoints
python -m experiments.weights verify checkpoints
(cd weights && sha256sum -c SHA256SUMS)
```

The helper checks the predictor SHA-256 and a digest of the target encoder's tensor names, shapes, dtypes and contents. Set `PROBESHARE_VENDOR` and `PROBESHARE_CHECKPOINTS` to use alternative directories for the two source checkouts and the two external models. Pass the same checkpoint directory to the download helper.

## Run a paired comparison

Choose a physical GPU and set the matching EGL device. The examples use GPU 0. The dry run prints the resolved profile before any model or simulator is loaded.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m experiments.evaluate --task object-reach --start A --dry-run
python -m experiments.evaluate --task object-reach --start A --method probeshare --output work/probeshare-A.json
python -m experiments.evaluate --task object-reach --start A --method dense --output work/dense-A.json
```

Each run writes a new JSON file. Omit `--output` to generate a unique name under `work/episodes/`. Compare completed records with the same scene, seed, initial observation hash, goal hash and first population hash. Later observations and candidate populations depend on each planner's executed actions. Table 1 aggregates four paired starts per task. Run both methods for each of `--start A`, `B`, `C` and `D`. The [evaluation manifest](../splits/evaluation.json) maps each label to a kitchen and task seed. For an independent comparison, replace `--start A` with your own `--scene ID --seed N`.

Object Reach uses a fixed set of mug starts selected by comparing ProbeShare against the initial probe bank. The two selected seeds each gave a positive mean reward difference across the two kitchens. Interpret this ablation as an exploratory comparison on those starts.

| Task argument | Horizon | Actions | Episode metric |
| --- | ---: | ---: | --- |
| `reach` | 1 | 5 | Mean progress of the end effector |
| `object-reach` | 1 | 5 | Mean progress of the held mug |
| `obstacle` | Up to 5 | 18 | Terminal progress of the end effector |
| `push` | Up to 5 | 18 | Whether the flour bag ends closer to its target |

Progress at step *t* is `max(0, 1 - d_t / d_0)`, where `d_t` measures the distance to the target. Push uses the strict comparison `d_18 < d_0`. This counts any decrease in distance, including small movements.

All four tasks use 1,024 candidates, 20 elites, 15 rounds at the first decision and 10 thereafter. Each command spans two imagined substeps. At every decision, the robot executes the first command of the final CEM mean. The remaining mean sequence initializes the next search. The planning horizon shortens near the end of long episodes.

### Summarize matched episodes

To compare the runs above, use

```bash
python -m experiments.compare work/dense-A.json work/probeshare-A.json
```

Pass more file pairs in the same command to aggregate multiple starts. The script checks input hashes and search settings, rejects incomplete pairs and audit runs, and reports the ratio of mean planning times. For Push the mean score equals the fraction of episodes ending closer to the goal.

### Reproducibility across machines

Use the same software versions, graphics driver, GPU model and simulator assets for each pair. Physics initialization and camera rendering can vary across machines. The random seed fixes the search within a given environment. Small differences in observations can change the encoded features and the selected action. Compare initial and goal hashes within each pair. Replanning can amplify these differences over the course of an episode.

### Timing and accuracy

The timer includes sampling, probe selection, prediction, feature reconstruction, scoring and CEM updates. It excludes simulator execution, image encoding, checkpoint loading and compilation warm-up. Dense CEM uses compiled batches of 16. ProbeShare uses batches of 8, compiled on short tasks and eager on long tasks. Use the ratio of the two mean episode planning times for speedup.

For a functional check, add `--first-only --rounds 2 2 --candidates 64 --eager`. This runs one decision with a reduced search budget. The default attention backend is `sdpa`. If the PyTorch build lacks fused grouped-query attention, `--attention sdpa_cudnn` selects RoboJEPA's cuDNN implementation.

For a separate prediction audit, add `--audit`. The planner applies the selected sequence's coefficients to first-step probe grids, and a separate dense evaluation forecasts the same executed action. The next observation is encoded after execution. The JSON records `shared_next_l1` and `dense_next_l1` for ProbeShare. Audit runs retain extra grids, so use ordinary runs for timing.

### Ablations

| Method | Change relative to `probeshare` |
| --- | --- |
| `init-only` | Reuse the original bank throughout a decision without adding probes |
| `geometry` | Use geometric weights without the learned similarity adjustment |
| `no-direction` | Skip the paired directional correction |

The ranking experiment in Table 3 compares costs on fixed candidate pools. The CLI above runs closed-loop episodes, where each planner's choices influence later pools.
