import pytest
import torch

from kabosu import checkpoint
from kabosu.features import Hydra
from kabosu.network import KabosuNet


@pytest.fixture(scope="session")
def weights_dir(tmp_path_factory):
    """An untrained checkpoint of the released size, exported like a release (the real weights are not used by tests)."""
    torch.manual_seed(1)
    net = KabosuNet(128, 4, 2, conv=32)
    ckpt = tmp_path_factory.mktemp("ckpt") / "model.pt"
    torch.save({"config": {"width": 128, "depth": 4, "heads": 2, "conv": 32}, "model": net.state_dict(),
                "teacher": net.state_dict()}, ckpt)
    out = tmp_path_factory.mktemp("weights")
    checkpoint.export(ckpt, out, Hydra(2, 4, (1, 2, 4, 8)))
    return out
