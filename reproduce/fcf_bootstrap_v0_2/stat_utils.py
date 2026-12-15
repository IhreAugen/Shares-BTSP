"""Block resampling of each horizon's ordered return observations. All moments share resamples."""
import numpy as np


def bootstrap_moments(x, b, B, rng):
    x = np.asarray(x, float)
    n = len(x)
    assert 1 <= b <= n
    # Circular consecutive blocks, drawn independently; truncate the last block.
    start = rng.integers(n, size=(B, (n+b-1)//b, 1))
    idx = ((start + np.arange(b)[None,None,:]) % n).reshape(B,-1)[:, :n]
    contributions = x[:,None]**np.arange(1,5)[None,:]
    return contributions.mean(axis=0), contributions[idx].mean(axis=1)


def confidence_boxes(x, b, B, rng, alpha=.05):
    center, boot = bootstrap_moments(x,b,B,rng)
    return boxes_from_boot(center,boot,alpha)


def boxes_from_boot(center, boot, alpha=.05):
    # Legacy-looking marginal percentile intervals; actual original algorithm unavailable.
    marginal = np.quantile(boot, [alpha/2,1-alpha/2], axis=0).T
    # Absolute standardized bootstrap deviations, common quantile across all 4 moments.
    # Not a finite sample confidence guarantee; scales held fixed across resamples.
    scale = boot.std(axis=0, ddof=1)
    active = scale > 0
    z = np.zeros_like(boot)
    z[:,active] = (boot[:,active]-center[active])/scale[active]
    q = np.quantile(np.max(np.abs(z),axis=1), 1-alpha, method='higher')
    simultaneous = np.column_stack([center-q*scale,center+q*scale])
    bonf = np.quantile(boot, [alpha/8,1-alpha/8], axis=0).T
    return {'center':center, 'marginal':marginal, 'simultaneous':simultaneous,
            'bonferroni':bonf, 'critical':float(q), 'bootstrap_sd':scale}


def horizon(log_returns, h, scale=1):
    a = np.lib.stride_tricks.sliding_window_view(log_returns, h, axis=-1).sum(axis=-1)
    return 100*np.expm1(a)/scale
