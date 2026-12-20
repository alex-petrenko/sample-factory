# Custom models

Adding custom models in Sample Factory is simple, but if you get stuck feel free to raise an issue on our [GitHub Page](https://github.com/alex-petrenko/sample-factory/issues).

## Actor Critic models in Sample Factory
Actor Critic models in Sample Factory are composed of three components:

- Encoder - Process input observations (images, vectors) and map them to a vector. This is the part of the model you will most likely want to customize.
- Core - Intergrate vectors from one or more encoders, can optionally include a single- or multi-layer LSTM/GRU in a memory-based agent.
- Decoder - Apply additional layers to the output of the model core before computing the policy and value outputs.

Regardless of the component customization, you can use your resulting model in "shared weights" or "separate weights" regime
(either sharing or not sharing the weights between the policy and value networks). This is controlled by
the `--actor_critic_share_weights=[True|False]` command line argument.
 
On top of that, you can register an entire custom Actor Critic model. This can be useful for more complex models, 
for example centralized critic for multi-agent envs,
asymmetric actor-critic where critic observes more information, which can be useful in sim-to-real, and so on.

## Custom model template

The factory calls the registered actor-critic with `(cfg, obs_space, action_space)`.
This custom model always shares weights between the actor and critic. Keep `--actor_critic_share_weights=True` when using it.
It uses the default encoder, core and decoder.
To customize individual components instead, fill in the corresponding templates below, including `get_out_size()`, before registering them.

```python3
from sample_factory.algo.utils.context import global_model_factory
from sample_factory.model.actor_critic import ActorCriticSharedWeights, obs_space_without_action_mask
from sample_factory.model.core import ModelCore
from sample_factory.model.decoder import Decoder
from sample_factory.model.encoder import Encoder
from sample_factory.utils.typing import ActionSpace, Config, ObsSpace


class CustomEncoder(Encoder):
    def __init__(self, cfg: Config, obs_space: ObsSpace):
        super().__init__(cfg)
        # build custom encoder architecture
        ...

    def forward(self, obs_dict):
        # custom forward logic
        ...


class CustomCore(ModelCore):
    def __init__(self, cfg: Config, input_size: int):
        super().__init__(cfg)
        # build custom core architecture
        ...

    def forward(self, head_output, rnn_states):
        # custom forward logic
        ...


class CustomDecoder(Decoder):
    def __init__(self, cfg: Config, decoder_input_size: int):
        super().__init__(cfg)
        # build custom decoder architecture
        ...

    def forward(self, core_output):
        # custom forward logic
        ...


class CustomActorCritic(ActorCriticSharedWeights):
    def __init__(self, cfg: Config, obs_space: ObsSpace, action_space: ActionSpace):
        super().__init__(global_model_factory(), obs_space_without_action_mask(obs_space), action_space, cfg)
        # Add custom layers here or override forward_head, forward_core or forward_tail.


def register_model_components():
    global_model_factory().register_actor_critic_factory(CustomActorCritic)

    # Alternatively, register only the components you have implemented:
    # global_model_factory().register_encoder_factory(CustomEncoder)
    # global_model_factory().register_model_core_factory(CustomCore)
    # global_model_factory().register_decoder_factory(CustomDecoder)
```

Call `register_model_components()` before `run_rl(cfg)` in your training script and before `enjoy(cfg)` in your evaluation script.
See the [custom environment template](custom-environments.md) for both entry points.

## Examples

Examples of model customizations can be found in:

* `sf_examples/train_custom_env_custom_model.py`
* `sf_examples/isaacgym_examples/train_isaacgym.py`
* `sf_examples/dmlab/dmlab_model.py`
* `sf_examples/vizdoom/doom/doom_model.py`