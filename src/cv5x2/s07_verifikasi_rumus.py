"""Verify the statistics implementation before the final analysis:
(1) manual step-by-step computation, (2) cross-check against mlxtend.evaluate.paired_ttest_5x2cv
on the same split of the scikit-learn breast cancer dataset,
(3) Holm matched against statsmodels.

Inputs: the breast cancer dataset loaded by scikit-learn; statistik.py.
Outputs: verifikasi_rumus.json in DIR_STAT.
Run command: python -X utf8 s07_verifikasi_rumus.py
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import math

import mlxtend
import numpy as np
import statsmodels
from mlxtend.evaluate import paired_ttest_5x2cv
from scipy import stats
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.multitest import multipletests

from statistik import dietterich_5x2cv, holm
from umum import DIR_STAT, Log, tulis_json_atomik

log = Log("s07_verifikasi_rumus")
hasil = {"versi": {"mlxtend": mlxtend.__version__, "statsmodels": statsmodels.__version__}}

# (1) manual computation in pure Python
d = [[0.012, 0.008], [0.010, 0.015], [0.004, 0.009], [0.011, 0.006], [0.013, 0.007]]
s2 = []
for a, b in d:
    m = (a + b) / 2
    s2.append((a - m) ** 2 + (b - m) ** 2)
t_manual = d[0][0] / math.sqrt(sum(s2) / 5)
p_manual = 2 * stats.t.sf(abs(t_manual), 5)
r = dietterich_5x2cv(d)
hasil["manual"] = {"t_manual": t_manual, "t_fungsi": r["t"], "p_manual": p_manual, "p_fungsi": r["p"],
                   "cocok": abs(t_manual - r["t"]) < 1e-12 and abs(p_manual - r["p"]) < 1e-12}
r_neg = dietterich_5x2cv(-np.asarray(d))
hasil["tanda_dibalik_p_sama"] = abs(r_neg["p"] - r["p"]) < 1e-15 and abs(r_neg["t"] + r["t"]) < 1e-15

# (2) cross-check with mlxtend (splits identical to the mlxtend implementation)
X, y = load_breast_cancer(return_X_y=True)
uji_silang = []
for seed in (1, 42, 123):
    e1 = LogisticRegression(max_iter=5000)
    e2 = DecisionTreeClassifier(random_state=0)
    t_ml, p_ml = paired_ttest_5x2cv(e1, e2, X, y, random_seed=seed)
    rng = np.random.RandomState(seed)
    dd = np.zeros((5, 2))
    for i in range(5):
        X1, X2, y1, y2 = train_test_split(X, y, test_size=0.5, random_state=rng.randint(low=0, high=32767))
        for j, (Xa, Xb, ya, yb) in enumerate([(X1, X2, y1, y2), (X2, X1, y2, y1)]):
            dd[i, j] = e1.fit(Xa, ya).score(Xb, yb) - e2.fit(Xa, ya).score(Xb, yb)
    rr = dietterich_5x2cv(dd)
    uji_silang.append({"seed": seed, "t_mlxtend": t_ml, "t_fungsi": rr["t"], "p_mlxtend": p_ml, "p_fungsi": rr["p"],
                       "cocok": abs(t_ml - rr["t"]) < 1e-10 and abs(p_ml - rr["p"]) < 1e-10})
hasil["mlxtend"] = uji_silang

# (3) Holm vs statsmodels
rng = np.random.default_rng(42)
kasus = [rng.uniform(0, 0.2, 4), rng.uniform(0, 0.2, 3), rng.uniform(0, 0.2, 7),
         np.array([0.01, 0.01, 0.04, 0.5]), np.array([0.6660, 9.07e-5, 1.07e-4, 0.0016]),
         np.array([0.3, 0.4, 0.9])]
holm_cek = []
for p in kasus:
    a, b = holm(p), multipletests(p, method="holm")[1]
    holm_cek.append({"p": p.tolist(), "holm_fungsi": a.tolist(), "holm_statsmodels": b.tolist(),
                     "cocok": bool(np.allclose(a, b, rtol=0, atol=1e-15))})
hasil["holm"] = holm_cek
hasil["semua_cocok"] = (hasil["manual"]["cocok"] and hasil["tanda_dibalik_p_sama"]
                        and all(x["cocok"] for x in uji_silang) and all(x["cocok"] for x in holm_cek))
tulis_json_atomik(hasil, DIR_STAT / "verifikasi_rumus.json")
log(hasil)
if not hasil["semua_cocok"]:
    raise SystemExit("Verifikasi rumus GAGAL")
