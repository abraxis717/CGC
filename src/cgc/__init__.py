"""Cubic Geometric Core (CGC): research PyTorch reference."""
from .ecsg_e0 import ECSGE0Cell, forward, phi, phip, project_s3, require_float64
from .checked import analytic_grad, forward_s3, gd_step, mse_loss
from .four_channel import CGC120
