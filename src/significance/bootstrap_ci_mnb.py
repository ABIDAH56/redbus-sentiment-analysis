"""Bootstrap 95% confidence intervals (accuracy, weighted F1) for the three embedding + MultinomialNB models.

Inputs: outputs of reproduce_mnb_predictions.py and mcnemar_bootstrap.py, and the prediction CSVs of notebooks 03-06.
Outputs: CSV, JSON and logs in statistik/bootstrap_ci_mnb/ (existing files are not overwritten).
Run: python src/significance/bootstrap_ci_mnb.py

Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import STAT_DIR, MNB_DIR, PRED
import os, io, sys, json, hashlib, platform, datetime
import numpy as np, pandas as pd, scipy, sklearn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score

OUTD = str(STAT_DIR / "bootstrap_ci_mnb")
for _d in ("hasil", "log"):
    os.makedirs(os.path.join(OUTD, _d), exist_ok=True)
STAT = str(STAT_DIR)
PRED_BARU = str(MNB_DIR / "prediksi")
F_REKAP3 = str(MNB_DIR / "metrik" / "rekap_metrik_reproduksi.csv")
F_SKRIP_ASLI = str(Path(__file__).resolve().parent / "mcnemar_bootstrap.py")
F_IDX = os.path.join(STAT, "bootstrap_indeks_seed42.npy")
F_CI_LAMA = os.path.join(STAT, "bootstrap_ci95.csv")
F_SAMPEL_LAMA = os.path.join(STAT, "bootstrap_sampel.csv")
URUT = ["negatif", "netral", "positif"]
SEED, B, N = 42, 1000, 2438
rd = dict(encoding="utf-8-sig", keep_default_na=False, na_values=[""])
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()

MNB = {"Word2Vec + MultinomialNB": "Word2Vec_MultinomialNB_prediksi.csv",
       "FastText + MultinomialNB": "FastText_MultinomialNB_prediksi.csv",
       "IndoBERT + MultinomialNB": "IndoBERT_MultinomialNB_prediksi.csv"}
LAMA = {"TF-IDF Unigram + MultinomialNB": ("Unigram_prediksi.csv", "pred_Naive_Bayes"),   # = the sources in mcnemar_bootstrap.py
        "TF-IDF Unigram + LinearSVC": ("Unigram_prediksi.csv", "pred_SVM"),
        "Word2Vec + LinearSVC": ("Word2Vec_prediksi.csv", "pred_LinearSVC"),
        "FastText + LinearSVC": ("FastText_prediksi.csv", "pred_LinearSVC"),
        "IndoBERT + LinearSVC": ("IndoBERT_prediksi.csv", "pred_LinearSVC"),
        "IndoBERT + Fine-tuning": ("FT_prediksi.csv", "pred_FineTuning")}

OUT = {"csv": os.path.join(OUTD, "hasil", "bootstrap_ci95_per_model.csv"),
       "detail": os.path.join(OUTD, "hasil", "bootstrap_ci95_detail.json"),
       "konfig": os.path.join(OUTD, "log", "konfigurasi_bootstrap.json"),
       "env": os.path.join(OUTD, "log", "environment.txt"),
       "manifest": os.path.join(OUTD, "log", "manifest_md5.json")}
assert not [p for p in OUT.values() if os.path.exists(p)], "File output sudah ada; tidak ditimpa."

INPUT = ([os.path.join(PRED_BARU, f) for f in MNB.values()] + [str(PRED[f]) for f in sorted({f for f, _ in LAMA.values()})]
         + [F_REKAP3, F_SKRIP_ASLI, F_IDX, F_CI_LAMA, F_SAMPEL_LAMA])
MD5_AWAL = {p: md5(p) for p in INPUT}
assert MD5_AWAL[F_IDX] == "9fe0e2995babc1ffa01839167c71eae6"

# data (reference order = mcnemar_bootstrap.py)
ref = pd.read_csv(str(PRED["Unigram_prediksi.csv"]), **rd)
y = ref["label"].to_numpy()
V = {}
P_mnb = {}
for m, f in MNB.items():
    d = pd.read_csv(os.path.join(PRED_BARU, f), **rd)
    V[m] = {"kolom_tepat_review_id_y_true_y_pred": list(d.columns) == ["review_id", "y_true", "y_pred"],
            "baris_2438": len(d) == N,
            "review_id_unik": bool(d["review_id"].is_unique),
            "review_id_urutan_sama_acuan_bootstrap_lama": bool((d["review_id"].values == ref["review_id"].values).all()),
            "y_true_sama_label_acuan": bool((d["y_true"].values == y).all()),
            "tanpa_nilai_kosong": bool(d.notna().all().all() and (d.astype(str) != "").all().all()),
            "y_pred_hanya_kelas_sah": set(d["y_pred"]) <= set(URUT)}
    P_mnb[m] = d["y_pred"].to_numpy()
ids = {m: pd.read_csv(os.path.join(PRED_BARU, f), **rd)["review_id"].to_numpy() for m, f in MNB.items()}
V["_antar_file"] = {"review_id_identik_ketiga_file": all((ids[m] == ids["Word2Vec + MultinomialNB"]).all() for m in ids)}
D_lama = {f: pd.read_csv(str(PRED[f]), **rd) for f in sorted({f for f, _ in LAMA.values()})}
for f, d in D_lama.items():   # same as the assert in mcnemar_bootstrap.py
    assert len(d) == N and (d["review_id"].values == ref["review_id"].values).all() and (d["label"].values == y).all(), f
P_lama = {m: D_lama[f][k].to_numpy() for m, (f, k) in LAMA.items()}


def f1w(yy, pp):
    return precision_recall_fscore_support(yy, pp, labels=URUT, average="weighted", zero_division=0)[2]


# point estimates + check against reproduce_mnb_predictions.py
rekap3 = pd.read_csv(F_REKAP3, encoding="utf-8-sig").set_index("Representasi")
titik = {}
for m, p in P_mnb.items():
    acc, fw = accuracy_score(y, p) * 100, f1w(y, p) * 100
    fw_tanpa_labels = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)[2] * 100
    r = rekap3.loc[m.split(" + ")[0]]
    titik[m] = {"accuracy_pct": acc, "f1_weighted_pct": fw}
    V[m].update({"accuracy_sama_tahap3_presisi_penuh": abs(acc - float(r["Accuracy"])) < 1e-9,
                 "f1w_sama_tahap3_presisi_penuh": abs(fw - float(r["F1-weighted"])) < 1e-9,
                 "f1w_labels_URUT_sama_tanpa_labels": abs(fw - fw_tanpa_labels) < 1e-12,
                 "f1w_sama_f1_score_weighted": abs(fw - f1_score(y, p, labels=URUT, average="weighted", zero_division=0) * 100) < 1e-12})

# bootstrap indices
rng = np.random.default_rng(SEED)
IDX_regen = rng.integers(0, len(y), size=(B, len(y)))
IDX = np.load(F_IDX, allow_pickle=False)
idx_info = {"shape": list(IDX.shape), "dtype": str(IDX.dtype), "min": int(IDX.min()), "maks": int(IDX.max()),
            "identik_dengan_default_rng_42_regenerasi": bool(np.array_equal(IDX, IDX_regen)),
            "rata2_ulasan_unik_per_iterasi": float(np.mean([len(np.unique(r)) for r in IDX]))}
assert idx_info["identik_dengan_default_rng_42_regenerasi"] and IDX.shape == (B, N)

# bootstrap (same loop as mcnemar_bootstrap.py)
P_all = {**P_lama, **P_mnb}
sampel = {m: {"accuracy": [], "f1_weighted": []} for m in P_all}
gagal = {m: 0 for m in P_all}
cek_f1score = {m: 0.0 for m in P_mnb}
for b in range(B):
    ii = IDX[b]; yb = y[ii]
    for m, p in P_all.items():
        try:
            pb = p[ii]
            a, f = accuracy_score(yb, pb) * 100, f1w(yb, pb) * 100
            sampel[m]["accuracy"].append(a); sampel[m]["f1_weighted"].append(f)
            if m in P_mnb:
                cek_f1score[m] = max(cek_f1score[m], abs(f - f1_score(yb, pb, labels=URUT, average="weighted", zero_division=0) * 100))
        except Exception:
            gagal[m] += 1

# proof of method equivalence: the 6 earlier models
ci_lama = pd.read_csv(F_CI_LAMA, encoding="utf-8-sig").set_index("model")
sp_lama = pd.read_csv(F_SAMPEL_LAMA, encoding="utf-8-sig")
bukti = {}
for m in LAMA:
    s = sp_lama[sp_lama["model"] == m].sort_values("iterasi")
    a_new, f_new = np.array(sampel[m]["accuracy"]), np.array(sampel[m]["f1_weighted"])
    ci_new = [np.percentile(a_new, 2.5), np.percentile(a_new, 97.5), np.percentile(f_new, 2.5), np.percentile(f_new, 97.5)]
    ci_old = [ci_lama.loc[m, k] for k in ("acc_ci_bawah", "acc_ci_atas", "f1w_ci_bawah", "f1w_ci_atas")]
    bukti[m] = {"selisih_maks_sampel_accuracy": float(np.abs(a_new - s["accuracy"].to_numpy()).max()),
                "selisih_maks_sampel_f1w": float(np.abs(f_new - s["f1_weighted"].to_numpy()).max()),
                "selisih_maks_batas_ci": float(np.max(np.abs(np.array(ci_new) - np.array(ci_old, float)))),
                "resample_berhasil": len(a_new), "resample_gagal": gagal[m]}
    bukti[m]["identik"] = bukti[m]["selisih_maks_sampel_accuracy"] < 1e-9 and bukti[m]["selisih_maks_sampel_f1w"] < 1e-9 \
        and bukti[m]["selisih_maks_batas_ci"] < 1e-9
metode_sama = all(v["identik"] for v in bukti.values())

# CIs of the three MNB models
baris, detail = [], {}
for m in MNB:
    detail[m] = {}
    for met, key in [("accuracy", "accuracy_pct"), ("f1_weighted", "f1_weighted_pct")]:
        s = np.array(sampel[m][met])
        lo, hi = float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))
        pe = float(titik[m][key])
        d = {"point_estimate_pct": pe, "ci95_lower_pct": lo, "ci95_upper_pct": hi,
             "point_estimate": pe / 100, "ci95_lower": lo / 100, "ci95_upper": hi / 100,
             "n_iterations": int(B), "resample_berhasil": int(len(s)), "resample_gagal": int(gagal[m]),
             "nilai_tidak_valid_nan_inf": int((~np.isfinite(s)).sum()),
             "bootstrap_mean_pct": float(s.mean()), "bootstrap_sd_pct": float(s.std(ddof=1)),
             "bootstrap_min_pct": float(s.min()), "bootstrap_max_pct": float(s.max()),
             "sampel_per_iterasi_pct": s.tolist()}
        d["valid_0_1_dan_bawah_le_atas"] = bool(0 <= d["ci95_lower"] <= d["ci95_upper"] <= 1 and 0 <= d["point_estimate"] <= 1)
        d["estimasi_titik_di_dalam_ci"] = bool(lo <= pe <= hi)
        detail[m][met] = d
        baris.append({"model": m, "metric": "Accuracy" if met == "accuracy" else "F1-weighted",
                      "point_estimate": f"{d['point_estimate']:.10f}", "ci95_lower": f"{d['ci95_lower']:.10f}",
                      "ci95_upper": f"{d['ci95_upper']:.10f}", "n_iterations": B, "random_seed": SEED,
                      "point_estimate_pct": f"{pe:.8f}", "ci95_lower_pct": f"{lo:.8f}", "ci95_upper_pct": f"{hi:.8f}",
                      "resample_berhasil": len(s), "resample_gagal": gagal[m], "ci_method": "percentile 2.5/97.5",
                      "sampling": "paired, with replacement, indeks bootstrap_indeks_seed42.npy"})
    V[m]["resample_1000_berhasil_0_gagal"] = len(sampel[m]["accuracy"]) == B and gagal[m] == 0
    V[m]["f1_score_sama_di_semua_iterasi"] = cek_f1score[m] < 1e-12
    V[m]["ci_valid"] = all(detail[m][k]["valid_0_1_dan_bawah_le_atas"] for k in detail[m])

V = {m: {k: bool(v) for k, v in d.items()} for m, d in V.items()}   # numpy.bool_ -> bool (safe for JSON)
metode_sama = bool(metode_sama)
semua_valid = bool(metode_sama and all(all(v.values()) for v in V.values()))

# serialize first, then write (no half-written files)
JS = dict(ensure_ascii=False, indent=1, allow_nan=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
waktu = datetime.datetime.now().isoformat(timespec="seconds")
buf = io.StringIO(); pd.DataFrame(baris).to_csv(buf, index=False); TXT_CSV = buf.getvalue()
TXT_DETAIL = json.dumps({"waktu": waktu, "estimasi_dan_ci": detail, "validasi": V, "semua_valid": semua_valid,
                         "bukti_kesamaan_metode_6_model_lama": bukti, "metode_identik_dengan_skrip_asli": metode_sama,
                         "indeks_bootstrap": idx_info}, **JS)
TXT_KONFIG = json.dumps({"waktu": waktu, "sumber_metode": {"file": F_SKRIP_ASLI, "md5": MD5_AWAL[F_SKRIP_ASLI]},
               "random_seed": SEED, "generator": "numpy.random.default_rng(42).integers(0, 2438, size=(1000, 2438))",
               "indeks": {"file": F_IDX, "md5": MD5_AWAL[F_IDX], **idx_info},
               "n_iterations": B, "n_uji": N, "sampling": "dengan replacement, berpasangan (indeks sama untuk semua model per iterasi)",
               "unit_resampling": "baris (pasangan y_true, y_pred per review_id)",
               "metrik": {"accuracy": "sklearn.metrics.accuracy_score * 100",
                          "f1_weighted": "precision_recall_fscore_support(labels=['negatif','netral','positif'], average='weighted', zero_division=0)[2] * 100"},
               "ci": "np.percentile(sampel, 2.5) dan np.percentile(sampel, 97.5), interpolasi linear bawaan",
               "estimasi_titik": "metrik pada 2.438 ulasan utuh",
               "skala": "dihitung dalam persen seperti skrip asli; kolom proporsi = persen/100",
               "penanganan_iterasi_gagal": "try/except, dihitung sebagai resample_gagal (sama dengan skrip asli)",
               "urutan_acuan": "review_id dan label Unigram_prediksi.csv (= urutan split uji)",
               "tidak_dilakukan": ["fitting/prediksi baru", "McNemar", "Holm", "perubahan artikel"]}, **JS)
try:
    from threadpoolctl import threadpool_info
    blas = [{k: d.get(k) for k in ("internal_api", "version", "num_threads")} for d in threadpool_info()]
except Exception as e:
    blas = f"tidak tersedia: {e}"
TXT_ENV = (f"Waktu jalan      : {waktu}\nPlatform         : {platform.platform()}\nPython           : {sys.version}\n"
           f"numpy            : {np.__version__}\npandas           : {pd.__version__}\nscikit-learn     : {sklearn.__version__}\n"
           f"scipy            : {scipy.__version__}\nthreadpool (BLAS): {json.dumps(blas)}\n\n"
           "Bootstrap enam model lama (08_REV3) dijalankan dengan Python 3.13.2, numpy 2.2.6, scipy 1.15.3,\n"
           "scikit-learn 1.6.1, pandas 2.2.3 (mcnemar_bootstrap_lingkungan.json): sama dengan lingkungan ini.\n")

with open(OUT["csv"], "x", encoding="utf-8-sig", newline="") as fh:
    fh.write(TXT_CSV)
for k, t in (("detail", TXT_DETAIL), ("konfig", TXT_KONFIG), ("env", TXT_ENV)):
    with open(OUT[k], "x", encoding="utf-8", newline="") as fh:
        fh.write(t)
md5_akhir = {p: md5(p) for p in INPUT}
TXT_MANIFEST = json.dumps({"waktu": waktu, "input_md5_sebelum": MD5_AWAL, "input_md5_sesudah": md5_akhir,
                           "input_tidak_berubah": all(md5_akhir[p] == v for p, v in MD5_AWAL.items()),
                           "skrip": {os.path.abspath(__file__): md5(os.path.abspath(__file__))},
                           "output": {p: md5(p) for k, p in OUT.items() if k != "manifest"}}, **JS)
with open(OUT["manifest"], "x", encoding="utf-8", newline="") as fh:
    fh.write(TXT_MANIFEST)

print("Metode identik dengan skrip asli (6 model lama direproduksi):", metode_sama)
for m in LAMA:
    print(f"   {m:32s} selisih maks sampel acc {bukti[m]['selisih_maks_sampel_accuracy']:.2e} f1w {bukti[m]['selisih_maks_sampel_f1w']:.2e} batas CI {bukti[m]['selisih_maks_batas_ci']:.2e}")
for m in MNB:
    for met in ("accuracy", "f1_weighted"):
        d = detail[m][met]
        print(f"{m:26s} {met:11s} titik {d['point_estimate_pct']:.6f}  CI [{d['ci95_lower_pct']:.6f}, {d['ci95_upper_pct']:.6f}]  "
              f"berhasil {d['resample_berhasil']} gagal {d['resample_gagal']}")
print("Validasi gagal:", {m: [k for k, v in V[m].items() if not v] for m in V})
print("Semua valid:", semua_valid, "| input tidak berubah:", all(md5_akhir[p] == v for p, v in MD5_AWAL.items()))
