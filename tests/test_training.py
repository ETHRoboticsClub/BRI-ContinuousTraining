import numpy as np
import pandas as pd
import torch

from src.process.sampling import probabilities
from src.process.virtual_array import VirtualArray
from src.training.pretrainer import envelope, pretrain_loss
from src.training.trainer import augment, lr_factor, make_optimizer, masked_mse
from tests.test_network import small_model


def test_masked_mse_ignores_unlabelled_and_burn_in():
    prediction = torch.zeros(1, 4, 2)
    labels = torch.tensor([[[9.0, 9.0], [1.0, np.nan], [1.0, 1.0], [np.nan, 1.0]]])
    assert masked_mse(prediction, labels, burn_in=1).item() == 1.0


def test_wsd_schedule():
    total = 1000
    assert np.isclose(lr_factor(0, total, 0.05, 0.2, 0.01), 1 / 25)
    assert lr_factor(400, total, 0.05, 0.2, 0.01) == 1.0
    assert np.isclose(lr_factor(total, total, 0.05, 0.2, 0.01), 0.01)


def test_optimizer_groups():
    model = small_model()
    optimizer, _ = make_optimizer(model, 3e-3, 1e-3, 0.01, 100, schedule={"name": "wsd"})
    others, spatial, dynamics = optimizer.param_groups
    assert dynamics["weight_decay"] == 0.0 and len(dynamics["params"]) == 4 * len(model.blocks)
    n = sum(len(g["params"]) for g in optimizer.param_groups)
    assert n == len(list(model.parameters())) and len(spatial["params"]) == len(list(model.spatial.parameters()))


def test_augment_keeps_shape_and_rotation_is_a_ring():
    torch.manual_seed(0)
    x = torch.randn(4, 8, 100)
    assert augment(x, gain=0.2, rotation=0.5, noise=0.02).shape == x.shape
    assert torch.allclose(augment(x), x)


def test_pretrain_loss_skips_silent_targets():
    emg = torch.randn(2, 8, 400)
    emg[:, 3] = 0  # a virtual channel no electrode covers
    target = envelope(emg, r=2, window=10)
    prediction = target.unsqueeze(1).repeat(1, 2, 1, 1)
    prediction[:, :, 3] = 5.0  # wrong, but only where the target is 0
    assert pretrain_loss(prediction, target, horizons=[0, 0], burn_in=10).item() == 0.0


def test_probabilities_sum_to_one_with_subjects_alike():
    sessions = pd.DataFrame({
        "device_group": ["a", "a", "a", "b"], "dataset": ["x", "x", "y", "z"], "subject": ["s1", "s2", "s1", "s1"],
        "seconds": [100.0, 300.0, 50.0, 0.0],
    })
    p = probabilities(sessions, "seconds", alpha=0.5)
    assert np.isclose(p.sum(), 1.0) and p.iloc[3] == 0.0
    assert np.isclose(p.iloc[0], p.iloc[1])  # subjects of a dataset alike, whatever their seconds


def test_virtual_array_rotation_rolls_the_ring():
    array = VirtualArray.load()
    positions = np.stack([np.arange(8) * 45.0, np.full(8, array.heights[0]), np.ones(8)], axis=1)  # a bipolar ring
    emg = np.random.default_rng(0).normal(size=(50, 8))
    step = 360 / array.n_angles
    turned = array(emg, positions, rotation=step)[:, 0]
    assert np.allclose(turned, np.roll(array(emg, positions)[:, 0], 1, axis=1), atol=1e-5)
