"""Nonnegative growth-rate projection for KH PINN inference.

This does not alter training, weights, checkpoints or PDE residuals.
"""

import numpy as np
import torch


def project_numpy(cr, ci):
    """Return spectral prediction with nonnegative ci."""
    return np.asarray(cr), np.maximum(np.asarray(ci), 0.0)


def project_torch(cr, ci):
    """Return differentiable nonnegative output projection."""
    return cr, torch.clamp_min(ci, 0.0)


def eigenvalue_nonnegative(model, M, alpha):
    """Evaluate a trained KH PINN with projected growth rate."""
    cr_raw, ci_raw = model.eigenvalue(M, alpha)
    return project_torch(cr_raw, ci_raw)
