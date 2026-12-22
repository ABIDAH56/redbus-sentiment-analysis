"""5x2cv for 8 classical models. Each unit (fold x representation group) is saved atomically and can be resumed.

Inputs: the locked fold indices, the IndoBERT feature cache, and KEPUTUSAN_KESETARAAN.json (must show lulus_semua = true).
Outputs: per-unit prediction CSV and JSON files under DIR_PRED/<run>/.
Run command: python -X utf8 s06_5x2cv_klasik.py (stops if the equivalence gate has not passed).
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import json
import time

import numpy as np

from umum import (DIR_KESETARAAN, DIR_PRED, ID2LABEL, KELOMPOK, N_REP, Log, indeks_fold, jalankan_embedding,
                  jalankan_tfidf, klasifikasi_vektor, md5_file, metrik, muat_cache_indobert, muat_data, muat_fold,
                  simpan_prediksi, tulis_json_atomik)

log = Log("s06_5x2cv_klasik")
gerbang = DIR_KESETARAAN / "KEPUTUSAN_KESETARAAN.json"
if not gerbang.exists() or not json.loads(gerbang.read_text(encoding="utf-8"))["lulus_semua"]:
    raise RuntimeError("Uji kesetaraan belum lulus; 5x2cv tidak dijalankan.")

df = muat_data()
fd = muat_fold(df)
X_ib = muat_cache_indobert(df)
teks = df["teks_ml"].values
y = df["label_id"].values


def selesai(run, kunci):
    p = DIR_PRED / run / f"{kunci}.json"
    if not p.exists():
        return False
    inf = json.loads(p.read_text(encoding="utf-8"))
    if md5_file(DIR_PRED / run / f"{kunci}.csv") != inf["md5_prediksi"]:
        raise RuntimeError(f"{run}/{kunci}: MD5 prediksi tidak cocok dengan penanda")
    return True


for r in range(1, N_REP + 1):
    for j in (1, 2):
        run = f"r{r}_f{j}"
        (DIR_PRED / run).mkdir(parents=True, exist_ok=True)
        latih, uji = indeks_fold(fd, r, j)
        for grup in ("tfidf", "w2v", "ft", "ib"):
            if all(selesai(run, k) for k in KELOMPOK[grup]):
                log(f"{run}/{grup}: sudah selesai, dilewati."); continue
            t0 = time.time()
            if grup == "tfidf":
                pred, info = jalankan_tfidf(teks[latih], y[latih], teks[uji])
            elif grup in ("w2v", "ft"):
                pred, info = jalankan_embedding(grup, teks[latih].tolist(), y[latih], teks[uji].tolist())
            else:
                pred, info = klasifikasi_vektor("ib", X_ib[latih], y[latih], X_ib[uji])
            for kunci in KELOMPOK[grup]:
                yp = np.array([ID2LABEL[int(v)] for v in pred[kunci]])
                simpan_prediksi(DIR_PRED / run / f"{kunci}.csv", df["review_id"].values[uji], df["label"].values[uji], yp)
                m = metrik(df["label"].values[uji], yp)
                tulis_json_atomik({"replikasi": r, "fold": j, "model": kunci, "n_latih_fold": len(latih),
                                   "metrik_uji": m, "info_representasi": info,
                                   "md5_prediksi": md5_file(DIR_PRED / run / f"{kunci}.csv")},
                                  DIR_PRED / run / f"{kunci}.json")
                log(f"{run}/{kunci}: accuracy {m['accuracy'] * 100:.2f}% | F1-weighted {m['f1_weighted'] * 100:.2f}%")
            log(f"{run}/{grup}: {time.time() - t0:.1f} detik")
log("Selesai semua model klasik.")
