"""NaN-aware signal helpers."""
import warnings
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def odd(n, lo=5):
    n = max(int(round(n)), lo)
    return n if n % 2 else n + 1


def runs(mask):
    """(start, end_exclusive) for each run of True."""
    m = np.concatenate([[0], np.asarray(mask, int), [0]])
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def interp_gaps(a, max_gap):
    a = np.asarray(a, float)
    if np.isnan(a).all():
        return a.copy()
    s = pd.Series(a)
    isn = s.isna()
    grp = (isn != isn.shift()).cumsum()
    run = isn.groupby(grp).transform("sum")
    out = s.interpolate(limit_area="inside").values
    out[(isn & (run > max_gap)).values] = np.nan
    return out


def savgol_nan(a, win, poly=2, deriv=0, delta=1.0):
    a = np.asarray(a, float)
    out = np.full_like(a, np.nan)
    for s, e in runs(~np.isnan(a)):
        seg = a[s:e]
        if e - s >= win:
            out[s:e] = savgol_filter(seg, win, poly, deriv=deriv, delta=delta)
        elif deriv == 0:
            out[s:e] = seg
        elif e - s >= 2:
            out[s:e] = np.gradient(seg, delta)
    return out


def roll(a, win, how="median"):
    r = pd.Series(np.asarray(a, float)).rolling(max(1, int(win)), center=True, min_periods=1)
    if how == "median":
        return r.median().values
    if how == "mean":
        return r.mean().values
    if how == "max":
        return r.max().values
    if how.startswith("q"):
        return r.quantile(float(how[1:]) / 100).values
    raise ValueError(how)


def fill(a):
    s = pd.Series(np.asarray(a, float))
    if s.isna().all():
        return s.values
    return s.interpolate(limit_direction="both").values


def nanmedian(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def nanmean(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def angle(a, b, c):
    """Angle at b (degrees) for (T,2) arrays."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def norm(v):
    return np.linalg.norm(v, axis=-1)
