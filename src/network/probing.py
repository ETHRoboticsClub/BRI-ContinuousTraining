import layertrace as lt
import torch


def frames_channels_first(out: torch.Tensor) -> torch.Tensor:
    """(B, d, L) -> (B * L, d): one row per frame, in the same order as "tokens" on (B, L, d)."""
    return out.transpose(1, 2).reshape(-1, out.shape[1])


# metrics per kind of layer (fresh instances per call: Drift keeps state per probe). LinearProbe fits with scikit-learn
# on the CPU: layertrace's torch backend fits on the activations' device, and on a GPU its ~2000 tiny L-BFGS steps
# every 5 epochs (20 fits: 4 layers x 5 folds) are launch and sync latency, not arithmetic
def linear_probe():
    return lt.LinearProbe(every=5, backend="sklearn")


def spatial_metrics():  # the envelope features of the front-end: is the movement in them already?
    return lt.ActivationStats(), lt.EffectiveRank(), lt.Drift(), linear_probe(), lt.PCA(every=5)


def ssm_metrics():  # the S5 layer alone: its activations and how they spread
    return lt.ActivationStats(), lt.EffectiveRank(), lt.Drift(), lt.Histogram(every=5)


def block_metrics():  # a whole S5 block (norm, S5, GLU, residual)
    return lt.EffectiveRank(), lt.Drift(), linear_probe(), lt.PCA(every=5)


def output_metrics():  # the predicted joints
    return lt.ActivationStats(), linear_probe()
