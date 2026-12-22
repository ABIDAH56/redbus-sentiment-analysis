"""Dietterich (1998) 5x2cv paired t-test and Holm (1979) step-down correction.

Formulas (Dietterich 1998; Raschka 2018, section 4.11):
    d_ij   = Acc(model 1) - Acc(model 2) on replication i, fold j
    dbar_i = (d_i1 + d_i2) / 2
    s2_i   = (d_i1 - dbar_i)^2 + (d_i2 - dbar_i)^2
    t      = d_11 / sqrt( (1/5) * sum_i s2_i ),   df = 5
    p      = 2 * P(T_5 >= |t|)   (two-sided)

Inputs: function arguments only (a (5, 2) difference array, or a list of p-values).
Outputs: returned values only; this module writes no files.
Run command: none; imported by s07_verifikasi_rumus.py.
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import numpy as np
from scipy import stats


def dietterich_5x2cv(d):
    """d: array (5, 2) of metric differences per replication (row) and fold (column), in locked order."""
    d = np.asarray(d, dtype=float)
    if d.shape != (5, 2):
        raise ValueError(f"d harus berukuran (5, 2), bukan {d.shape}")
    dbar = d.mean(axis=1)
    s2 = (d[:, 0] - dbar) ** 2 + (d[:, 1] - dbar) ** 2
    penyebut = np.sqrt(s2.sum() / 5.0)
    if penyebut == 0:
        raise ZeroDivisionError("sum s2_i = 0: kedua model identik di setiap fold; t tidak terdefinisi")
    t = d[0, 0] / penyebut
    p = 2.0 * stats.t.sf(abs(t), df=5)
    return {"d11": float(d[0, 0]), "dbar_i": dbar.tolist(), "s2_i": s2.tolist(),
            "jumlah_s2": float(s2.sum()), "penyebut": float(penyebut),
            "t": float(t), "df": 5, "p": float(p)}


def holm(pvals):
    """Holm step-down: p_adj(k) = max_{j<=k} min(1, (m-j+1) p_(j)); returned in the input order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    urut = np.argsort(p, kind="stable")
    adj_urut = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[urut]))
    adj = np.empty(m)
    adj[urut] = adj_urut
    return adj
