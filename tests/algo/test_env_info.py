import pytest

from sample_factory.algo.utils.context import reset_global_context
from sample_factory.algo.utils.env_info import obtain_env_info_in_a_separate_process
from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env


def make_broken_env(full_env_name, cfg=None, env_config=None, render_mode=None):
    raise RuntimeError("env creation failed")


def test_env_info_process_crash_raises():
    """If the env can't be created in the separate process, we should get an error instead of hanging forever."""
    register_env("broken_env", make_broken_env)
    argv = ["--algo=APPO", "--env=broken_env", "--experiment=test_env_info_crash", "--use_env_info_cache=False"]
    parser, _ = parse_sf_args(argv)
    cfg = parse_full_cfg(parser, argv)

    try:
        with pytest.raises(RuntimeError, match="before returning a result"):
            obtain_env_info_in_a_separate_process(cfg)
    finally:
        reset_global_context()
