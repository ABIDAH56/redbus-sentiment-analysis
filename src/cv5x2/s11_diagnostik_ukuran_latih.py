"""Post-hoc diagnostic (not part of the significance test): is the drop in accuracy of the embedding models in the
5x2cv experiment caused by the 50% training-set size?
Test data: the 2,438 original test reviews (80:20 split). Training data: 100% or 50% (stratified subsample of the
9,751 original training reviews, seeds 1..5). Fine-tuning models are not included.
Inputs: data and cached IndoBERT features loaded by umum.py.
Outputs: detailed and summary CSV tables in DIR_EVAL.
Run: python -X utf8 s11_diagnostik_ukuran_latih.py
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from umum import (DIR_EVAL, ID2LABEL, Log, jalankan_embedding, jalankan_tfidf, klasifikasi_vektor, metrik,
                  muat_cache_indobert, muat_data, tulis_csv_atomik)

log = Log("s11_diagnostik_ukuran_latih")
df = muat_data()
X_ib = muat_cache_indobert(df)
pos_tr_all = np.flatnonzero(df["split"].values == "train")
pos_te = np.flatnonzero(df["split"].values == "test")
teks, y, lab = df["teks_ml"].values, df["label_id"].values, df["label"].values
baris = []
skenario = [("100%", None)] + [("50%", s) for s in range(1, 6)]
for nama, seed in skenario:
    if seed is None:
        pos_tr = pos_tr_all
    else:
        pos_tr, _ = train_test_split(pos_tr_all, train_size=0.5, stratify=y[pos_tr_all], random_state=seed)
        pos_tr = np.sort(pos_tr)
    pred = {}
    p, _ = jalankan_tfidf(teks[pos_tr], y[pos_tr], teks[pos_te]); pred.update(p)
    for j in ("w2v", "ft"):
        p, inf = jalankan_embedding(j, teks[pos_tr].tolist(), y[pos_tr], teks[pos_te].tolist()); pred.update(p)
        baris.append({"skenario": nama, "seed_subsampel": seed, "model": f"{j}_kosakata", "accuracy": inf["ukuran_kosakata"]})
    p, _ = klasifikasi_vektor("ib", X_ib[pos_tr], y[pos_tr], X_ib[pos_te]); pred.update(p)
    for k, v in pred.items():
        m = metrik(lab[pos_te], np.array([ID2LABEL[int(i)] for i in v]))
        baris.append({"skenario": nama, "seed_subsampel": seed, "model": k, "accuracy": round(m["accuracy"] * 100, 2),
                      "prediksi_netral": m["prediksi_netral"], "n_latih": len(pos_tr)})
    log(nama, seed, "selesai")
hasil = pd.DataFrame(baris)
tulis_csv_atomik(hasil, DIR_EVAL / "diagnostik_ukuran_latih_detail.csv")
ring = hasil.groupby(["model", "skenario"])["accuracy"].agg(["mean", "min", "max"]).round(2).unstack("skenario")
tulis_csv_atomik(ring.reset_index().set_axis(["model"] + [f"{a}_{b}" for a, b in ring.columns], axis=1),
                 DIR_EVAL / "diagnostik_ukuran_latih_ringkasan.csv")
log("\n" + ring.to_string())
