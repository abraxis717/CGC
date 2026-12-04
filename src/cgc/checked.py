"""Validated public adapters for the pinned E0 research implementation."""
import torch

from . import ecsg_e0 as _e0


def _validate_training_batch(x, y):
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError('X_REQUIRES_FLOAT64_BxD_SAME_DEVICE')
    if x.shape[0] == 0:
        raise ValueError('NONEMPTY_TRAINING_BATCH_REQUIRED')
    if (not isinstance(y, torch.Tensor) or y.ndim != 1
            or y.shape[0] != x.shape[0] or y.dtype != torch.float64
            or y.device != x.device):
        raise ValueError('Y_REQUIRES_FLOAT64_B_SAME_DEVICE')
    if not torch.isfinite(y).all():
        raise ValueError('NONFINITE_INPUT')


def mse_loss(w, x, y):
    """Mean squared error for a nonempty, aligned float64 batch."""
    _validate_training_batch(x, y)
    return _e0.mse_loss(w, x, y)


def analytic_grad(w, x, y):
    """Analytic gradient of the same validated MSE objective."""
    _validate_training_batch(x, y)
    return _e0.analytic_grad(w, x, y)


def gd_step(w, x, y, learning_rate):
    """Differentiable gradient step using the validated training batch."""
    _validate_training_batch(x, y)
    return _e0.gd_step(w, x, y, learning_rate)


def forward_s3(mu, m_packed, t_packed, x):
    """Evaluate the packed S3 representation with strictly ranked moments."""
    if (not all(isinstance(z, torch.Tensor) for z in (mu, m_packed, t_packed, x))
            or mu.ndim != 1 or mu.numel() == 0
            or m_packed.ndim != 1 or t_packed.ndim != 1):
        raise ValueError('S3_BAD_SHAPES_OR_TYPES')
    return _e0.forward_s3(mu, m_packed, t_packed, x)
