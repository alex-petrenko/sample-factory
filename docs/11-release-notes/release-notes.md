# Recent releases

##### v2.2.1

* Support PyTorch 2.16, which removed `torch.jit.script`. With 2.2.0 the training code fails to import on fresh installs on Python 3.11+, where pip picks torch 2.16 (#355)
* Faster advantage (GAE) computation: 2-2.7x faster than the previous TorchScript version on CPU (#355)
* Documentation fixes: custom actor-critic model template (@tandede, #353), EnvPool launcher example (@tandede, #354),
  inference worker flag in the batched sampling guide (@tandede, #352), contribution guide branch names (@tandede, #348)

##### v2.2.0

Requires Python 3.10+ (tested on 3.10 and 3.11, Linux and macOS incl. Apple Silicon).
Versions 2.1.2 and 2.1.3 were never published to PyPI, their changes are included here.

New features:

* Export trained models to ONNX (`sample_factory.export_onnx`) (@nkzawa, #306)
* PettingZoo Parallel API support and action masking, see [action masking](https://www.samplefactory.dev/07-advanced-topics/action-masking/) (@nkzawa, #305)
* NetHack integration, upgraded to NLE 1.0 so it installs with `pip install sample-factory[nethack]` (@BartekCupial, #289, #321)
* Fast evaluation with async sampling, e.g. `sf_examples.mujoco.fast_eval_mujoco` (@BartekCupial, #288)
* Weights & Biases charts now use env steps as the x-axis (previously W&B's internal logging step counter) (@BartekCupial, #307)
* `--wandb_dir` to choose where W&B writes its local files (previously always `./wandb`) (@fabioseel, #308)
* Windows support for training (@Ivan-267, #298)
* MuJoCo works on Apple Silicon (requires `mujoco>=3.0`) (#340)

Fixes:

* Action masks are now also applied in the learner: the PPO ratio, KL and exploration losses were computed with the unmasked policy (@olivia3395, #342)
* Load checkpoints saved before the 2022 model refactors, e.g. older pretrained models on the HuggingFace Hub (@sramireddy2, #338)
* Shell command injection via `video_name`, e.g. from a downloaded `config.json` (#337)
* Training hung forever if the environment failed to start in a subprocess (#340)
* Deterministic (argmax) actions for tuple action spaces with batch size > 1 (@Sivadheeraj5356, #339)
* V-trace fix (@alex404, #286), advantage summaries were never logged (@danielpalenicek, #332)
* `--train_for_seconds` was ignored (@lmBored, #330)
* PyTorch 2.6+ compatibility when loading checkpoints (@lychanl, #318)
* Recording videos: missing terminal frames (@tandede, #336), `FileExistsError` in multi-agent Doom (@lmBored, #324)
* Separate actor/critic weights with RNNs (`PackedSequence`) (@BartekCupial, #290)
* Example env resources (fonts) found regardless of the working directory (@im-ant)
* Dict observation space check (@alex404, #275)
* `enjoy` scripts returned a non-zero exit code on success (#340)
* Docs fixes (@paLeziart, #272; @klyuchnikova-ana, #291; @mitkozh, #328; @tandede, #343)

Dependency changes:

* `mujoco>=3.0,<5`. Note: Swimmer-v4 from `gymnasium<1.0` doesn't work with mujoco 3+
* `pettingzoo` extra no longer pulls `pettingzoo[classic]` (which failed to build), `onnx` extra includes `onnxscript`
* `envpool<0.9` (newer versions dropped the MuJoCo v4 environments)

Thank you to everyone who contributed to this release: Bartek Cupiał (@BartekCupial), Naoyuki (@nkzawa),
Sacha Sokoloski (@alex404), Fabio Seel (@fabioseel), Khoi (@lmBored), Yuyao Wang (@olivia3395),
Shashank Ramireddy (@sramireddy2), Siva dheeraj (@Sivadheeraj5356), Zhewen Tan (@tandede),
Daniel Palenicek (@danielpalenicek), Anthony Chen (@im-ant), Pierre-Alexandre Leziart (@paLeziart),
Dimitar Zhekov (@mitkozh), @Ivan-267, @lychanl, @klyuchnikova-ana!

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
