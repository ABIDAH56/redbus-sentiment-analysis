"""Exact McNemar tests (four pairs, Holm) and bootstrap 95% confidence intervals for six models.

Inputs: the prediction CSVs of notebooks 03-06.
Outputs: mcnemar_hasil.csv, bootstrap_indeks_seed42.npy, bootstrap_sampel.csv, bootstrap_ci95.csv and mcnemar_bootstrap_lingkungan.json in statistik/.
Run: python src/significance/mcnemar_bootstrap.py

Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import STAT_DIR, PRED
# Exact McNemar (4 pairs, Holm) and bootstrap 95% CI (6 models)
# Prediction files are only read.
#
# Test family (fixed before the computation):
#   (a) TF-IDF+MNB vs TF-IDF+LinearSVC               confirmatory
#   (b) TF-IDF+LinearSVC vs Word2Vec+LinearSVC       exploratory (best embedding chosen on the test data)
#   (c) IndoBERT+LinearSVC vs IndoBERT Fine-tuning   confirmatory
#   (d) IndoBERT Fine-tuning vs TF-IDF+LinearSVC     exploratory (best non-IndoBERT chosen on the test data)
# Exact McNemar: two-sided binomial, p=0.5, on the discordant pairs (scipy.stats.binomtest). Holm over 4 pairs, alpha 0.05.
# Bootstrap: seed 42 (numpy default_rng), 1000 resamples, the same row indices for all models in each iteration,
#   paired resampling of (label, prediction) rows, percentiles 2.5 and 97.5. F1-weighted:
#   precision_recall_fscore_support(average="weighted", labels=URUT, zero_division=0) -> same as the original evaluation
#   (a class without support gets weight 0, so labels=URUT does not change the value on the full data; checked below).
# Display rounding: metrics and CIs 2 decimals (percent); p-values 4 decimals (or scientific notation if < 0.0001).
import os, json, hashlib, platform
import numpy as np, pandas as pd, scipy, sklearn
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

HERE = str(STAT_DIR)
os.makedirs(HERE, exist_ok=True)
URUT = ["negatif", "netral", "positif"]
SEED, B, ALFA = 42, 1000, 0.05
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
rd = dict(encoding="utf-8-sig", keep_default_na=False, na_values=[""])

SUMBER = {  # article Table 5 models: (file, prediction column)
    "TF-IDF Unigram + MultinomialNB": ("Unigram_prediksi.csv", "pred_Naive_Bayes"),
    "TF-IDF Unigram + LinearSVC":     ("Unigram_prediksi.csv", "pred_SVM"),
    "Word2Vec + LinearSVC":           ("Word2Vec_prediksi.csv", "pred_LinearSVC"),
    "FastText + LinearSVC":           ("FastText_prediksi.csv", "pred_LinearSVC"),
    "IndoBERT + LinearSVC":           ("IndoBERT_prediksi.csv", "pred_LinearSVC"),
    "IndoBERT + Fine-tuning":         ("FT_prediksi.csv", "pred_FineTuning"),
}
TANPA_PREDIKSI = ["Word2Vec + MultinomialNB", "FastText + MultinomialNB", "IndoBERT + MultinomialNB"]
PASANGAN = [("(a)", "TF-IDF Unigram + MultinomialNB", "TF-IDF Unigram + LinearSVC", "konfirmatori"),
            ("(b)", "TF-IDF Unigram + LinearSVC", "Word2Vec + LinearSVC", "eksploratif"),
            ("(c)", "IndoBERT + LinearSVC", "IndoBERT + Fine-tuning", "konfirmatori"),
            ("(d)", "IndoBERT + Fine-tuning", "TF-IDF Unigram + LinearSVC", "eksploratif")]

files = sorted({f for f, _ in SUMBER.values()})
m0 = {f: md5(str(PRED[f])) for f in files}
D = {f: pd.read_csv(str(PRED[f]), **rd) for f in files}
ref = D["Unigram_prediksi.csv"]
for f, d in D.items():   # test samples, order and labels must be identical across files
    assert len(d) == 2438 and (d["review_id"].values == ref["review_id"].values).all() and (d["label"].values == ref["label"].values).all(), f
y = ref["label"].to_numpy()
P = {m: D[f][k].to_numpy() for m, (f, k) in SUMBER.items()}
benar = {m: (p == y) for m, p in P.items()}

def f1w(yy, pp): return precision_recall_fscore_support(yy, pp, labels=URUT, average="weighted", zero_division=0)[2]
# check: labels=URUT does not change F1-weighted on the full data, and full-data values = Table 5
TABEL5 = {"TF-IDF Unigram + MultinomialNB": (87.00, 84.90), "TF-IDF Unigram + LinearSVC": (87.24, 85.84),
          "Word2Vec + LinearSVC": (84.66, 82.66), "FastText + LinearSVC": (84.17, 82.13),
          "IndoBERT + LinearSVC": (86.83, 85.97), "IndoBERT + Fine-tuning": (89.01, 88.15)}
for m, p in P.items():
    a = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)[2]
    assert abs(a - f1w(y, p)) < 1e-12
    assert (round(accuracy_score(y, p) * 100, 2), round(a * 100, 2)) == TABEL5[m], m

# Exact McNemar + Holm
rows = []
for kode, m1, m2, sifat in PASANGAN:
    b1, b2 = benar[m1], benar[m2]
    n11, n00 = int((b1 & b2).sum()), int((~b1 & ~b2).sum())
    n10, n01 = int((b1 & ~b2).sum()), int((~b1 & b2).sum())
    assert n11 + n00 + n10 + n01 == len(y)
    p = binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue if n10 + n01 > 0 else 1.0
    rows.append({"pasangan": kode, "model_1": m1, "model_2": m2, "sifat": sifat,
                 "sama_benar": n11, "sama_salah": n00, "m1_benar_m2_salah": n10, "m1_salah_m2_benar": n01,
                 "total_diskordan": n10 + n01, "p_eksak_dua_sisi": p})
mc = pd.DataFrame(rows)
urut = np.argsort(mc["p_eksak_dua_sisi"].values); k = len(mc); adj = np.empty(k); run = 0.0
for i, j in enumerate(urut):                 # Holm step-down, monotone, capped at 1
    run = max(run, min(1.0, (k - i) * mc["p_eksak_dua_sisi"].values[j])); adj[j] = run
mc["p_holm"] = adj
mc["signifikan_holm_0.05"] = mc["p_holm"] < ALFA
mc.to_csv(os.path.join(HERE, "mcnemar_hasil.csv"), index=False, encoding="utf-8-sig")

# Bootstrap
rng = np.random.default_rng(SEED)
IDX = rng.integers(0, len(y), size=(B, len(y)))         # one index matrix is used for all models
np.save(os.path.join(HERE, "bootstrap_indeks_seed42.npy"), IDX)
sampel, gagal = [], {m: 0 for m in P}
for b in range(B):
    ii = IDX[b]; yb = y[ii]
    for m, p in P.items():
        try:
            pb = p[ii]
            sampel.append({"iterasi": b, "model": m, "accuracy": accuracy_score(yb, pb) * 100, "f1_weighted": f1w(yb, pb) * 100})
        except Exception:
            gagal[m] += 1
S = pd.DataFrame(sampel)
S.to_csv(os.path.join(HERE, "bootstrap_sampel.csv"), index=False, encoding="utf-8-sig")
ci = []
for m in list(SUMBER) + TANPA_PREDIKSI:
    if m in P:
        s = S[S["model"] == m]
        ci.append({"model": m, "accuracy_utuh": round(accuracy_score(y, P[m]) * 100, 2),
                   "acc_ci_bawah": np.percentile(s["accuracy"], 2.5), "acc_ci_atas": np.percentile(s["accuracy"], 97.5),
                   "f1w_utuh": round(f1w(y, P[m]) * 100, 2),
                   "f1w_ci_bawah": np.percentile(s["f1_weighted"], 2.5), "f1w_ci_atas": np.percentile(s["f1_weighted"], 97.5),
                   "resample_berhasil": len(s), "resample_gagal": gagal[m], "keterangan": ""})
    else:
        ci.append({"model": m, "resample_berhasil": 0, "resample_gagal": 0,
                   "keterangan": "CI tidak tersedia: prediksi per ulasan tidak tersimpan"})
CI = pd.DataFrame(ci)
CI.to_csv(os.path.join(HERE, "bootstrap_ci95.csv"), index=False, encoding="utf-8-sig")

assert all(md5(str(PRED[f])) == v for f, v in m0.items()), "File sumber berubah!"
json.dump({"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
           "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "seed": SEED, "resample": B,
           "rng": "numpy.random.default_rng(42).integers(0, 2438, size=(1000, 2438))",
           "mcnemar": "eksak, scipy.stats.binomtest dua sisi p=0.5 atas pasangan diskordan", "koreksi": "Holm, 4 pasangan, alfa 0.05",
           "ci": "persentil 2.5 dan 97.5", "md5_sumber": m0},
          open(os.path.join(HERE, "mcnemar_bootstrap_lingkungan.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(mc.to_string(index=False)); print(); print(CI.round(2).to_string(index=False))
