"""Final statistical analysis for the 5x2cv experiment.

Purpose: per-fold metrics, summary tables, Dietterich 5x2cv t-test (accuracy), Holm correction for k=4, k=3 and k=7,
descriptive F1-weighted, descriptive accuracy on the test subset without texts identical to training texts, and a
comparison of decisions with McNemar.
Inputs: verification output (DIR_STAT/verifikasi_rumus.json), prediction files (DIR_PRED), and the data and fold files
loaded by umum.py.
Outputs: CSV tables and summaries in DIR_EVAL and DIR_STAT.
Run: python -X utf8 s08_analisis_statistik.py
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English."""
import json

import numpy as np
import pandas as pd

from statistik import dietterich_5x2cv, holm
from umum import (DIR_EVAL, DIR_PRED, DIR_STAT, MODEL, N_REP, PASANGAN, Log, indeks_fold, md5_file, metrik,
                  muat_data, muat_fold, tulis_csv_atomik, tulis_json_atomik)

log = Log("s08_analisis_statistik")
ver = json.loads((DIR_STAT / "verifikasi_rumus.json").read_text(encoding="utf-8"))
if not ver["semua_cocok"]:
    raise RuntimeError("Verifikasi rumus belum lulus.")

df = muat_data()
fd = muat_fold(df)
teks = df["teks_ml"].values

# 1. per-fold metrics, recomputed from the prediction files
baris, baris_sub = [], []
for r in range(1, N_REP + 1):
    for j in (1, 2):
        run = f"r{r}_f{j}"
        latih, uji = indeks_fold(fd, r, j)
        set_latih = set(teks[latih])
        tanpa_identik = np.array([t not in set_latih for t in teks[uji]])
        for kunci in MODEL:
            inf = json.loads((DIR_PRED / run / f"{kunci}.json").read_text(encoding="utf-8"))
            f_pred = DIR_PRED / run / f"{kunci}.csv"
            assert md5_file(f_pred) == inf["md5_prediksi"], f"{run}/{kunci} MD5"
            pr = pd.read_csv(f_pred, encoding="utf-8-sig")
            assert (pr["review_id"].values == df["review_id"].values[uji]).all(), f"{run}/{kunci} review_id"
            assert (pr["y_true"].values == df["label"].values[uji]).all(), f"{run}/{kunci} label"
            m = metrik(pr["y_true"].values, pr["y_pred"].values)
            assert m == inf["metrik_uji"], f"{run}/{kunci}: metrik penanda != hitung ulang"
            baris.append({"replikasi": r, "fold": j, "model": kunci, "nama_model": MODEL[kunci],
                          "n_latih": len(latih), **m})
            ms = metrik(pr["y_true"].values[tanpa_identik], pr["y_pred"].values[tanpa_identik])
            baris_sub.append({"replikasi": r, "fold": j, "model": kunci, "n_uji_tanpa_identik": ms["n_uji"],
                              "accuracy_tanpa_identik": ms["accuracy"], "f1_weighted_tanpa_identik": ms["f1_weighted"],
                              "accuracy_semua": m["accuracy"]})
mf = pd.DataFrame(baris)
assert len(mf) == 10 * len(MODEL)
tulis_csv_atomik(mf, DIR_EVAL / "metrik_per_fold.csv")
sub = pd.DataFrame(baris_sub)
tulis_csv_atomik(sub, DIR_EVAL / "akurasi_tanpa_teks_identik_per_fold.csv")

ring = (mf.groupby("model", sort=False)
        .agg(accuracy_rata2=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
             accuracy_min=("accuracy", "min"), accuracy_maks=("accuracy", "max"),
             f1w_rata2=("f1_weighted", "mean"), f1w_sd=("f1_weighted", "std"),
             f1w_min=("f1_weighted", "min"), f1w_maks=("f1_weighted", "max"),
             prediksi_netral_rata2=("prediksi_netral", "mean"))
        .reset_index())
ring.insert(1, "nama_model", ring["model"].map(MODEL))
for k in ring.columns[2:]:
    if k != "prediksi_netral_rata2":
        ring[k] = (ring[k] * 100).round(2)
tulis_csv_atomik(ring, DIR_EVAL / "ringkasan_metrik.csv")
ring_sub = (sub.groupby("model", sort=False)
            .agg(accuracy_semua_rata2=("accuracy_semua", "mean"),
                 accuracy_tanpa_identik_rata2=("accuracy_tanpa_identik", "mean"),
                 f1w_tanpa_identik_rata2=("f1_weighted_tanpa_identik", "mean"),
                 n_uji_tanpa_identik_rata2=("n_uji_tanpa_identik", "mean")).reset_index())
for k in ["accuracy_semua_rata2", "accuracy_tanpa_identik_rata2", "f1w_tanpa_identik_rata2"]:
    ring_sub[k] = (ring_sub[k] * 100).round(2)
tulis_csv_atomik(ring_sub, DIR_EVAL / "ringkasan_akurasi_tanpa_teks_identik.csv")

# 2. per-fold differences and Dietterich test (accuracy)
piv_acc = mf.pivot_table(index=["replikasi", "fold"], columns="model", values="accuracy")
piv_f1 = mf.pivot_table(index=["replikasi", "fold"], columns="model", values="f1_weighted")
sel, uji, f1d = [], [], []
for kode, m1, m2, kel, eksp in PASANGAN:
    d = np.zeros((5, 2)); e = np.zeros((5, 2))
    for r in range(1, N_REP + 1):
        for j in (1, 2):
            d[r - 1, j - 1] = piv_acc.loc[(r, j), m1] - piv_acc.loc[(r, j), m2]
            e[r - 1, j - 1] = piv_f1.loc[(r, j), m1] - piv_f1.loc[(r, j), m2]
            sel.append({"pasangan": kode, "replikasi": r, "fold": j, "model_1": m1, "model_2": m2,
                        "accuracy_model_1": piv_acc.loc[(r, j), m1], "accuracy_model_2": piv_acc.loc[(r, j), m2],
                        "d_accuracy": d[r - 1, j - 1],
                        "f1w_model_1": piv_f1.loc[(r, j), m1], "f1w_model_2": piv_f1.loc[(r, j), m2],
                        "d_f1w": e[r - 1, j - 1]})
    res = dietterich_5x2cv(d)
    uji.append({"pasangan": kode, "model_1": MODEL[m1], "model_2": MODEL[m2],
                "status": "eksploratif" if eksp else "pra-ditentukan", "keluarga": kel,
                "d11_pp": res["d11"] * 100, "rata2_d_10fold_pp": d.mean() * 100, "sd_d_10fold_pp": d.std(ddof=1) * 100,
                "fold_model1_lebih_tinggi": int((d > 0).sum()), "fold_model2_lebih_tinggi": int((d < 0).sum()),
                "fold_sama": int((d == 0).sum()), "jumlah_s2": res["jumlah_s2"], "penyebut": res["penyebut"],
                "t": res["t"], "df": 5, "p": res["p"]})
    f1d.append({"pasangan": kode, "model_1": MODEL[m1], "model_2": MODEL[m2],
                "rata2_d_f1w_pp": e.mean() * 100, "sd_d_f1w_pp": e.std(ddof=1) * 100,
                "min_d_f1w_pp": e.min() * 100, "maks_d_f1w_pp": e.max() * 100,
                "fold_model1_lebih_tinggi": int((e > 0).sum()), "fold_model2_lebih_tinggi": int((e < 0).sum()),
                "catatan": "deskriptif; tidak ada p-value (5x2cv klasik dirancang untuk error rate)"})
tulis_csv_atomik(pd.DataFrame(sel), DIR_STAT / "selisih_per_fold.csv")
tulis_csv_atomik(pd.DataFrame(f1d), DIR_STAT / "f1_weighted_deskriptif_per_pasangan.csv")

hasil = pd.DataFrame(uji)
ALPHA = 0.05
for kel in ("awal_k4", "tambahan_k3"):
    m = hasil["keluarga"] == kel
    hasil.loc[m, "holm_p_keluarga"] = holm(hasil.loc[m, "p"].values)
    hasil.loc[m, "k_keluarga"] = int(m.sum())
hasil["k_keluarga"] = hasil["k_keluarga"].astype(int)
hasil["signifikan_holm_keluarga"] = hasil["holm_p_keluarga"] < ALPHA
hasil["holm_p_k7"] = holm(hasil["p"].values)
hasil["signifikan_holm_k7"] = hasil["holm_p_k7"] < ALPHA
tulis_csv_atomik(hasil, DIR_STAT / "dietterich_5x2cv_accuracy.csv")
for kel, nama in (("awal_k4", "holm_k4"), ("tambahan_k3", "holm_k3")):
    tulis_csv_atomik(hasil[hasil["keluarga"] == kel][["pasangan", "model_1", "model_2", "status", "t", "p",
                                                       "k_keluarga", "holm_p_keluarga", "signifikan_holm_keluarga"]],
                     DIR_STAT / f"{nama}.csv")
tulis_csv_atomik(hasil[["pasangan", "model_1", "model_2", "status", "t", "p", "holm_p_k7", "signifikan_holm_k7"]],
                 DIR_STAT / "holm_k7_sensitivitas.csv")

# 3. compare decisions with McNemar (article Table 8; p-values are not combined)
MCNEMAR_HOLM = {"a": 0.6660, "b": 9.07e-5, "c": 1.07e-4, "d": 0.0016, "e": 8.99e-5, "f": 0.0013, "g": 9.97e-51}
bnd = hasil[["pasangan", "model_1", "model_2", "keluarga"]].copy()
bnd["mcnemar_holm_p_tabel8"] = bnd["pasangan"].map(MCNEMAR_HOLM)
bnd["keputusan_mcnemar"] = np.where(bnd["mcnemar_holm_p_tabel8"] < ALPHA, "signifikan", "tidak signifikan")
bnd["keputusan_5x2cv"] = np.where(hasil["signifikan_holm_keluarga"], "signifikan", "tidak signifikan")
bnd["keputusan_sama"] = bnd["keputusan_mcnemar"] == bnd["keputusan_5x2cv"]
tulis_csv_atomik(bnd, DIR_STAT / "perbandingan_keputusan_mcnemar_vs_5x2cv.csv")

pd.set_option("display.width", 250)
log("\n" + ring.to_string(index=False))
log("\n" + hasil.round(6).to_string(index=False))
log("\n" + pd.DataFrame(f1d).round(3).to_string(index=False))
log("\n" + bnd.to_string(index=False))
log("\n" + ring_sub.to_string(index=False))
