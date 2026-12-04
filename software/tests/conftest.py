import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qvgg.calibrate import calibrate_model  # noqa: E402
from qvgg.models import build_model, make_model_cfg  # noqa: E402
from qvgg.quant import set_quant_enabled  # noqa: E402


@pytest.fixture(scope="session")
def calib_batches():
    g = torch.Generator().manual_seed(0)
    return [torch.randn(16, 3, 32, 32, generator=g) for _ in range(4)]


@pytest.fixture(scope="session")
def student(calib_batches):
    """Randomly initialised, calibrated, quantization-enabled student (CPU, FP32)."""
    torch.manual_seed(0)
    m = build_model(make_model_cfg("vgg16_sq"), quant=False)
    # give BN non-trivial running stats so activations look realistic
    m.train()
    with torch.no_grad():
        for x in calib_batches:
            m(x)
    m.eval()
    calibrate_model(m, calib_batches, n_batches=len(calib_batches), device=torch.device("cpu"),
                    log=lambda *a: None)
    return set_quant_enabled(m, True)
