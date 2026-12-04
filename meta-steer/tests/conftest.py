import os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pytest
import torch
torch.set_num_threads(1)


def pytest_configure(config):
    config.addinivalue_line("markers", "sim: needs the Meta-World simulator")
    config.addinivalue_line("markers", "slow: takes more than ~20 s")


@pytest.fixture(scope="session")
def tasks():
    from metasteer.envs import meta_world
    return meta_world.load_tasks("train", os.path.join(ROOT, "cache"), 0)
