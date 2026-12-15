# Recent releases

##### v2.2.0

Requires Python 3.10+ (tested on 3.10 and 3.11, Linux and macOS incl. Apple Silicon).
Versions 2.1.2 and 2.1.3 were never published to PyPI, their changes are included here.

New features:

* Export trained models to ONNX (`sample_factory.export_onnx`)
* PettingZoo Parallel API support and action masking, see [action masking](https://www.samplefactory.dev/07-advanced-topics/action-masking/)
* NetHack integration (`pip install sample-factory[nethack]`, NLE 1.0)
* Fast evaluation with async sampling (e.g. `sf_examples.mujoco.fast_eval_mujoco`)
* Log `env_steps` as the x-axis in Weights & Biases, `--wandb_dir` to set the W&B directory
* MuJoCo works on Apple Silicon (requires `mujoco>=3.0`)
* Windows support for training

Fixes:

* Action masks are now applied in the learner too: PPO ratio, KL and exploration losses were computed with the unmasked policy
* Load checkpoints saved before the 2022 model refactors (e.g. older pretrained models on the HuggingFace Hub)
* Shell command injection via `video_name` (e.g. from a downloaded `config.json`)
* Training hung forever if the environment failed to start in a subprocess
* Deterministic (argmax) actions for tuple action spaces with batch size > 1
* V-trace fix, advantage summaries were never logged, `--train_for_seconds` was ignored
* PyTorch 2.6+ compatibility (checkpoint loading)
* Recording videos: missing terminal frames, `FileExistsError` in multi-agent Doom
* `enjoy` scripts returned a non-zero exit code on success

Dependency changes:

* `mujoco>=3.0,<5`. Note: Swimmer-v4 from `gymnasium<1.0` doesn't work with mujoco 3+
* `pettingzoo` extra no longer pulls `pettingzoo[classic]` (which failed to build), `onnx` extra includes `onnxscript`
* `envpool<0.9` (newer versions dropped the MuJoCo v4 environments)

##### v2.1.1

* Windows support in serial mode (do not require `faster-fifo` on Windows)
* Allow Torch 2 (versions 2.0.1+ seem to work fine)

##### v2.1.0

* Use `gymnasium` instead of `gym` dependency. See https://gymnasium.farama.org/content/basic_usage/ New compatibility
layer added to automatically convert legacy `gym` environments to `gymnasium` environments. Still, it is likely that
some of the user code will need to be manually updated to use `gymnasium` instead of `gym`.
Apologies for the inconvenience, but hopefully this is the last major change before Gym API finally stabilizes.

##### v2.0.3

* Added cfg parameters `--lr_adaptive_min` and `--lr_adaptive_max` to control the minimum and maximum adaptive learning rate
* Added Brax environment support + custom brax renderer for enjoy scripts
* Automatically set `--recurrence` based on feed-forward vs RNN training
* Added `--enjoy_script` and `--train_script` for generating the model card when uploading to the Hugging Face Hub (thank you Andrew!)
* Fixed video name when generating Hugging Face model card
* Fixed small DMLab-related bug (thank you Lucy!)

##### v2.0.2

* `cfg.json` renamed to `config.json` for consistency with other HuggingFace integrations
* We can still load from legacy checkpoints (`cfg.json` will be renamed to `config.json`)
* Fixed a bug in enjoy.py with multi-agent envs

##### v2.0.1

* Added MuJoCo & IsaacGym examples to the PyPI package
* Added missing `__init__.py` files

##### v2.0.0

**Major update, adds new functionality, changes API and configuration parameters**

* Major API update, codebase rewritten from scratch for better maintainability and clarity
* Synchronous and asynchronous training modes
* Serial and parallel execution modes
* Support for vectorized and GPU-accelerated environments in batched sampling mode
* Integration with Hugging Face Hub
* New environment integrations, CI, and 40+ documentation pages

See [v1 to v2](../08-miscellaneous/v1-to-v2.md) transition guide for details.

##### v1.121.4
* Support Weights and Biases (see section "WandB support")
* More configurable population-based training: 
can set from command line whether or not to mutate gamma, plus the perturbation magnitude for all float hyperparams can also be set from command line:
```
--pbt_optimize_gamma: Whether to optimize gamma, discount factor, or not (experimental) (default: False)
--pbt_perturb_min: When PBT mutates a float hyperparam, it samples the change magnitude randomly from the uniform distribution [pbt_perturb_min, pbt_perturb_max] (default: 1.05)
--pbt_perturb_max: When PBT mutates a float hyperparam, it samples the change magnitude randomly from the uniform distribution [pbt_perturb_min, pbt_perturb_max] (default: 1.5)
```

##### v1.121.3
* Fixed a small bug related to population-based training (a reward shaping dictionary was assumed to be a flat dict,
while it could be a nested dict in some envs)

##### v1.121.2
* Fixed a bug that prevented Vizdoom *.cfg and *.wad files from being copied to site-packages during installation from PyPI
* Added example on how to use custom Vizdoom envs without modifying the source code (`sample_factory_examples/train_custom_vizdoom_env.py`)

##### v1.121.0
* Added fixed KL divergence penalty as in https://arxiv.org/pdf/1707.06347.pdf 
Its usage is highly encouraged in environments with continuous action spaces (i.e. set --kl_loss_coeff=1.0).
Otherwise numerical instabilities can occur in certain environments, especially when the policy lag is high

* More summaries related to the new loss

##### v1.120.2
* More improvements and fixes in runner interface, including support for NGC cluster

##### v1.120.1
* Runner interface improvements for Slurm

##### v1.120.0
* Support inactive agents. To deactivate an agent for a portion of the episode the environment should return `info={'is_active': False}` for the inactive agent. Useful for environments such as hide-n-seek.
* Improved memory consumption and performance with better shared memory management.
* Experiment logs are now saved into the experiment folder as `sf_log.txt`
* DMLab-related bug fixes (courtesy of @donghoonlee04 and @sungwoong. Thank you!)
