import pytest

from sample_factory.algo.utils.context import reset_global_context


@pytest.fixture(autouse=True, scope="module")
def isolate_global_context():
    """
    Tests register envs and models in the global context. Reset it around every test module, so that a test that
    fails before cleaning up (e.g. leaving a custom encoder registered) can't break the tests in other modules.
    """
    reset_global_context()
    yield
    reset_global_context()
