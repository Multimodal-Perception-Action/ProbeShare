# Third-party resources

ProbeShare uses the following upstream projects through their published interfaces. The setup instructions fetch these resources separately. Each project and dataset retains its own license and access terms.

| Resource | Role | Terms and attribution |
| --- | --- | --- |
| [RoboJEPA](https://github.com/facebookresearch/robo_jepa/tree/f93106f5f4a451fd526d51778aa8ab7c852eb824) | Frozen 1B predictor, action preprocessing, robot interfaces and dataset utilities | Meta Platforms, Inc. and affiliates, [CC BY-NC-SA 4.0](https://github.com/facebookresearch/robo_jepa/blob/f93106f5f4a451fd526d51778aa8ab7c852eb824/LICENSE) |
| [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812) | Frozen visual encoder | Meta Platforms, Inc. and affiliates, [code license](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/LICENSE) |
| [RoboCasa](https://github.com/robocasa/robocasa) | Kitchen simulator, assets and human demonstrations | [Project and dataset information](https://robocasa.ai/) |
| [DROID](https://droid-dataset.github.io/) | Robot demonstrations | [Dataset documentation](https://droid-dataset.github.io/droid/the-droid-dataset.html) |

The two small checkpoints in `weights/` contain ProbeShare action-metric parameters trained using teacher responses. The split lists identify source demonstrations. Raw demonstrations, simulator assets and upstream model weights are obtained from their original providers.
