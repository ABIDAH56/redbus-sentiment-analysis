"""Equivalence check of the new pipeline on the original 80:20 split for the 8 classical models (implementation check only).

Inputs: the split dataset (paths.SPLIT), the cached IndoBERT features, and the earlier prediction CSVs under paths.PRED and paths.MNB_DIR.
Outputs: prediction CSVs and the comparison table kesetaraan_klasik.csv (plus _info.json) under paths.CV_DIR.
Run: python -X utf8 s04_kesetaraan_klasik.py (run s03 first).
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import MNB_DIR, PRED, SEM  # noqa: E402
from umum import (DIR_KESETARAAN, ID2LABEL, MODEL, Log, jalankan_embedding, jalankan_tfidf,  # noqa: E402
                  klasifikasi_vektor, metrik, muat_cache_indobert, muat_data, simpan_prediksi,
                  tulis_csv_atomik, tulis_json_atomik)

log = Log("s04_kesetaraan_klasik")
OUT = DIR_KESETARAAN / "prediksi"
OUT.mkdir(parents=True, exist_ok=True)
LAMA = {
    "tfidf_mnb": (PRED["Unigram_prediksi.csv"], "pred_Naive_Bayes"),
    "tfidf_svc": (PRED["Unigram_prediksi.csv"], "pred_SVM"),
    "w2v_svc": (PRED["Word2Vec_prediksi.csv"], "pred_LinearSVC"),
    "ft_svc": (PRED["FastText_prediksi.csv"], "pred_LinearSVC"),
    "ib_svc": (PRED["IndoBERT_prediksi.csv"], "pred_LinearSVC"),
    "w2v_mnb": (MNB_DIR / "prediksi/Word2Vec_MultinomialNB_prediksi.csv", "y_pred"),
    "ft_mnb": (MNB_DIR / "prediksi/FastText_MultinomialNB_prediksi.csv", "y_pred"),
    "ib_mnb": (MNB_DIR / "prediksi/IndoBERT_MultinomialNB_prediksi.csv", "y_pred"),
}


def label_str(s):
    s = pd.Series(s)
    return s.map(ID2LABEL).values if pd.api.types.is_numeric_dtype(s) else s.astype(str).values


df = muat_data()
tr = df[df["split"] == "train"].reset_index(drop=True)
te = df[df["split"] == "test"].reset_index(drop=True)
y_tr = tr["label_id"].values
pred, info = {}, {}

p, i = jalankan_tfidf(tr["teks_ml"], y_tr, te["teks_ml"]); pred.update(p); info["tfidf"] = i
X_baru = {}
for jenis in ("w2v", "ft"):
    p, i, Xtr, Xte = jalankan_embedding(jenis, tr["teks_ml"].tolist(), y_tr, te["teks_ml"].tolist(), kembalikan_X=True)
    pred.update(p); info[jenis] = i; X_baru[jenis] = (Xtr, Xte)
X_ib = muat_cache_indobert(df)
pos_tr = df.index[df["split"] == "train"].values
pos_te = df.index[df["split"] == "test"].values
p, i = klasifikasi_vektor("ib", X_ib[pos_tr], y_tr, X_ib[pos_te]); pred.update(p); info["ib"] = i

# compare the Word2Vec/FastText vectors with the earlier files (read only)
nama_npy = {"w2v": "Word2Vec", "ft": "FastText"}
banding_vektor = {}
for jenis, (Xtr, Xte) in X_baru.items():
    Ltr = np.load(SEM / nama_npy[jenis] / f"{nama_npy[jenis]}_X_train.npy")
    Lte = np.load(SEM / nama_npy[jenis] / f"{nama_npy[jenis]}_X_test.npy")
    banding_vektor[jenis] = {"maks_selisih_abs_latih": float(np.abs(Xtr - Ltr).max()),
                             "maks_selisih_abs_uji": float(np.abs(Xte - Lte).max())}
log("Perbandingan vektor dengan berkas lama:", banding_vektor)

baris = []
for kunci in MODEL:
    if kunci == "ib_ft":
        continue
    yp = label_str(pred[kunci])
    simpan_prediksi(OUT / f"{kunci}.csv", te["review_id"], te["label"], yp)
    m = metrik(te["label"].values, yp)
    f_lama, kol = LAMA[kunci]
    lama = pd.read_csv(f_lama, encoding="utf-8-sig")
    assert (lama["review_id"].values == te["review_id"].values).all(), f"urutan review_id {kunci}"
    yl = label_str(lama[kol])
    m_lama = metrik(te["label"].values, yl)
    baris.append({"model": kunci, "nama": MODEL[kunci],
                  "accuracy_baru": round(m["accuracy"] * 100, 4), "accuracy_asli_dari_prediksi": round(m_lama["accuracy"] * 100, 4),
                  "f1w_baru": round(m["f1_weighted"] * 100, 4), "f1w_asli_dari_prediksi": round(m_lama["f1_weighted"] * 100, 4),
                  "prediksi_netral_baru": m["prediksi_netral"], "prediksi_netral_asli": m_lama["prediksi_netral"],
                  "kesamaan_prediksi_persen": round(float((yp == yl).mean() * 100), 4),
                  "jumlah_prediksi_berbeda": int((yp != yl).sum())})
hasil = pd.DataFrame(baris)
tulis_csv_atomik(hasil, DIR_KESETARAAN / "kesetaraan_klasik.csv")
tulis_json_atomik({"info_pipeline": info, "perbandingan_vektor": banding_vektor},
                  DIR_KESETARAAN / "kesetaraan_klasik_info.json")
log("\n" + hasil.to_string(index=False))
log("Info:", info)
