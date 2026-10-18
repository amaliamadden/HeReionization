"""Normalized Fourier windows used by the bubble-profile examples."""
import numpy as np


def top_hat_window(x):
    """Unit-normalized spherical top hat, including a stable k -> 0 limit."""
    x = np.asarray(x, dtype=float)
    result = np.empty_like(x)
    small = np.abs(x) < 0.05
    x2 = x[small]**2
    result[small] = 1 - x2/10 + x2**2/280 - x2**3/15120
    y = x[~small]
    result[~small] = 3*(np.sin(y)-y*np.cos(y))/y**3
    return result

