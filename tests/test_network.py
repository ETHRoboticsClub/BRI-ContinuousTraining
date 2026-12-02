import torch

from src.network.model import JOINTS, Model
from src.network.s5 import S5, hippo_n
from src.network.spatial import SpatialConv
from src.training.trainer import model_kwargs

PARAMS = {  # params.yaml model:, smaller
    "d_model": 16, "d_state": 16, "s5_blocks": 2, "dropout": 0.0, "kernel_size": 3, "learned_spatial": True,
    "spatial_filters": None, "envelope_s": 0.05, "n_blocks": 2,
}


def small_model(seed: int = 0) -> Model:
    torch.manual_seed(seed)
    return Model(**model_kwargs(PARAMS, fs=200, r=2)).eval()


def test_hippo_n_is_stable_and_conjugate():
    eigenvalues, _ = hippo_n(8)
    assert torch.allclose(eigenvalues.real, torch.full((8,), -0.5, dtype=torch.float64))
    imag = eigenvalues.imag.sort().values
    assert torch.allclose(imag, -imag.flip(0), atol=1e-9)  # conjugate pairs


def test_s5_convolution_equals_recurrence():
    torch.manual_seed(0)
    ssm = S5(channels=4, state_size=8, blocks=2)
    u = torch.randn(2, 4, 50)
    y = ssm(u)
    state, steps = ssm.initial_state(2), []
    for k in range(u.shape[-1]):
        out, state = ssm.step(u[..., k], state)
        steps.append(out)
    assert torch.allclose(y, torch.stack(steps, dim=-1), atol=1e-4)


def test_model_shape():
    model = small_model()
    assert model(torch.randn(3, 8, 400)).shape == (3, 200, JOINTS)


def test_model_is_causal():
    model = small_model()
    emg = torch.randn(1, 8, 400)
    later = emg.clone()
    later[..., 300:] = torch.randn(1, 8, 100)
    with torch.no_grad():
        a, b = model(emg), model(later)
    assert torch.allclose(a[:, :150], b[:, :150], atol=1e-5)  # frames up to sample 300 do not change
    assert not torch.allclose(a[:, 150:], b[:, 150:])


def test_spatial_streams_from_its_history():
    """A frame computed from the last `history` samples alone matches the whole-sequence output."""
    torch.manual_seed(0)
    spatial = SpatialConv(channels=8, d_model=16, kernel_size=3, r=2, window=10).eval()
    emg = torch.randn(1, 8, 200)
    with torch.no_grad():
        whole = spatial(emg)
        end = 160  # frame end // r - 1 uses samples up to `end`
        buffer = emg[..., end - spatial.history : end]
        streamed = spatial(buffer)[..., -1]
    assert torch.allclose(whole[..., end // 2 - 1], streamed, atol=1e-5)
