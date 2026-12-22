"""Reproduce the per-review predictions of MultinomialNB on Word2Vec, FastText and IndoBERT vectors (MinMaxScaler(clip=True)).

Inputs: 07_dataset_split.csv, the embedding .npy files and IndoBERT_urutan_review_id.csv in semantik/, the confusion matrix and summary CSVs in rekap_perbandingan_lengkap/.
Outputs: predictions, confusion matrices, metrics and logs in reproduksi_mnb/ (existing files are not overwritten).
Run: python src/significance/reproduce_mnb_predictions.py

Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import MNB_DIR, SPLIT, SEM, REKAP
import os, sys, json, hashlib, platform, datetime
import numpy as np, pandas as pd, scipy, sklearn
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

OUTD = str(MNB_DIR)
F_SPLIT = str(SPLIT)
F_URUT = str(SEM / "IndoBERT" / "IndoBERT_urutan_review_id.csv")
F_REKAP = str(REKAP / "rekap_NB_MultinomialNB_embedding.csv")
for _d in ("prediksi", "confusion_matrix", "metrik", "log"):
    os.makedirs(os.path.join(OUTD, _d), exist_ok=True)
MODEL = ["Word2Vec", "FastText", "IndoBERT"]          # same loop order as the notebook
URUT = ["negatif", "netral", "positif"]
TARGET_CM = {"Word2Vec": [[591, 0, 124], [73, 0, 48], [169, 0, 1433]],
             "FastText": [[568, 0, 147], [66, 0, 55], [143, 0, 1459]],
             "IndoBERT": [[613, 10, 92], [86, 4, 31], [422, 22, 1158]]}
TARGET_ACC_F1W = {"Word2Vec": (83.02, 81.12), "FastText": (83.14, 81.09), "IndoBERT": (72.81, 72.62)}

md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
OUT = {
    "pred": {m: os.path.join(OUTD, "prediksi", f"{m}_MultinomialNB_prediksi.csv") for m in MODEL},
    "cm": {m: os.path.join(OUTD, "confusion_matrix", f"{m}_MultinomialNB_CM.csv") for m in MODEL},
    "rekap": os.path.join(OUTD, "metrik", "rekap_metrik_reproduksi.csv"),
    "report": os.path.join(OUTD, "metrik", "classification_report_reproduksi.txt"),
    "konfig": os.path.join(OUTD, "log", "konfigurasi_eksperimen.json"),
    "env": os.path.join(OUTD, "log", "environment.txt"),
    "manifest": os.path.join(OUTD, "log", "manifest_md5.json"),
}
semua_out = [p for v in OUT.values() for p in (v.values() if isinstance(v, dict) else [v])]
sudah = [p for p in semua_out if os.path.exists(p)]
assert not sudah, f"File output sudah ada, dihentikan agar tidak menimpa: {sudah}"

# inputs + initial MD5
F_X = {m: (str(SEM / m / f"{m}_X_train.npy"), str(SEM / m / f"{m}_X_test.npy")) for m in MODEL}
F_CMD = {m: str(REKAP / f"cm_{m}_MultinomialNB.csv") for m in MODEL}
INPUT = [F_SPLIT, F_URUT, F_REKAP] + [p for t in F_X.values() for p in t] + list(F_CMD.values())
MD5_AWAL = {p: md5(p) for p in INPUT}
assert MD5_AWAL[F_SPLIT] == "81dbada792ef8c1485ced0748421f328", "Split berbeda dari inventaris Drive."
EMBEDDING_MD5 = {  # embeddings used in the article: (train, test)
    "Word2Vec": ("e5847ffb5cb9a3b225ca211880da6be0", "b3c6f84059b78bb2d1879875fc56926f"),
    "FastText": ("8a1f9a93e7029a70411926df5e8aed46", "c18a3ed475f16e0b68d52795db8f0257"),
    "IndoBERT": ("839cd1568297c1caea8375557592c7a1", "58217969538ccd0813eb12c4bed204be"),
}
for m in MODEL:
    for p, h in zip(F_X[m], EMBEDDING_MD5[m]):
        if MD5_AWAL[p] != h:
            print(f"[WARNING] {os.path.basename(p)} differs from the embedding used in the article "
                  f"(MD5 {MD5_AWAL[p]}, expected {h}). Results can differ.")

# data (as in the notebook)
df = pd.read_csv(F_SPLIT, encoding="utf-8-sig", keep_default_na=False, na_values=[""])
tr = df[df["split"] == "train"].reset_index(drop=True)
te = df[df["split"] == "test"].reset_index(drop=True)
y_tr, y_te = tr["label"].values, te["label"].values
assert len(tr) == 9751 and len(te) == 2438
urut = pd.read_csv(F_URUT, encoding="utf-8-sig")
assert (urut.loc[urut["split"] == "train", "review_id"].values == tr["review_id"].values).all()
assert (urut.loc[urut["split"] == "test", "review_id"].values == te["review_id"].values).all()

# fitting + prediction (as in the notebook)
rekap_drive = pd.read_csv(F_REKAP, sep=";", decimal=",", encoding="utf-8-sig").set_index("Representasi")
KOL = ["Accuracy", "F1-weighted", "F1 negatif", "F1 netral", "F1 positif"]
baris, laporan_txt, detail, status = [], [], {}, {}
for nama in MODEL:
    X_tr = np.load(F_X[nama][0]); X_te = np.load(F_X[nama][1])
    assert X_tr.shape[0] == len(tr) and X_te.shape[0] == len(te)

    sc = MinMaxScaler(clip=True).fit(X_tr)                    # fit only on the training data
    m = MultinomialNB().fit(sc.transform(X_tr), y_tr)
    p = m.predict(sc.transform(X_te))

    acc = accuracy_score(y_te, p) * 100
    _, _, fw, _ = precision_recall_fscore_support(y_te, p, average="weighted", zero_division=0)
    pk, rk, f1, sup = precision_recall_fscore_support(y_te, p, labels=URUT, zero_division=0)
    cm = confusion_matrix(y_te, p, labels=URUT)
    rep = classification_report(y_te, p, labels=URUT, digits=4, zero_division=0)
    rep = "\n".join(l for l in rep.split("\n") if not l.lstrip().startswith("macro"))
    laporan_txt.append(f"{'=' * 66}\n{nama} + MinMaxScaler(clip=True) + MultinomialNB()\n{'=' * 66}\n{rep}\n"
                       + pd.DataFrame(cm, index=[f"asli_{k}" for k in URUT], columns=[f"pred_{k}" for k in URUT]).to_string() + "\n")

    nilai = {"Accuracy": acc, "F1-weighted": fw * 100, "F1 negatif": f1[0] * 100, "F1 netral": f1[1] * 100, "F1 positif": f1[2] * 100}
    pred = pd.DataFrame({"review_id": te["review_id"].values, "y_true": y_te, "y_pred": p})

    # leakage and integrity checks
    raw_te = X_te * sc.scale_ + sc.min_                          # test values before clipping
    rd = rekap_drive.loc[nama]
    cm_drive = pd.read_csv(F_CMD[nama], index_col=0, encoding="utf-8-sig").to_numpy().tolist()
    cek = {
        "cm_sama_persis_target": cm.tolist() == TARGET_CM[nama],
        "cm_sama_cm_drive": cm.tolist() == cm_drive,
        "accuracy_2desimal_sama_target": round(acc, 2) == TARGET_ACC_F1W[nama][0],
        "f1_weighted_2desimal_sama_target": round(fw * 100, 2) == TARGET_ACC_F1W[nama][1],
        "semua_metrik_2desimal_sama_rekap_drive": all(round(nilai[k], 2) == float(rd[k]) for k in KOL),
        "prediksi_netral_sama_rekap_drive": int((p == "netral").sum()) == int(rd["Prediksi netral"]),
        "jumlah_prediksi_2438": len(pred) == 2438,
        "review_id_unik": bool(pred["review_id"].is_unique),
        "review_id_urutan_sama_split_uji": bool((pred["review_id"].values == te["review_id"].values).all()),
        "y_true_sama_label_uji": bool((pred["y_true"].values == te["label"].values).all()),
        "tidak_ada_prediksi_kosong": bool(pred["y_pred"].notna().all() and (pred["y_pred"].astype(str) != "").all()),
        "prediksi_hanya_kelas_valid": set(pred["y_pred"]) <= set(URUT),
        "scaler_fit_hanya_latih_9751": int(sc.n_samples_seen_) == 9751,
        "mnb_fit_hanya_latih_2861_481_6409": m.class_count_.astype(int).tolist() == [2861, 481, 6409],
        "urutan_kelas_model_negatif_netral_positif": m.classes_.tolist() == URUT,
    }
    cek = {k: bool(v) for k, v in cek.items()}
    status[nama] = "LULUS" if all(cek.values()) else "GAGAL VALIDASI"
    detail[nama] = {
        "input": {"X_train": F_X[nama][0], "X_test": F_X[nama][1], "shape_train": list(X_tr.shape), "shape_test": list(X_te.shape),
                  "dtype": str(X_tr.dtype)},
        "scaler": {"kelas": "sklearn.preprocessing.MinMaxScaler", "params": sc.get_params(), "n_samples_seen_": int(sc.n_samples_seen_),
                   "nilai_uji_di_luar_0_1_sebelum_clip": int(((raw_te < 0) | (raw_te > 1)).sum()),
                   "baris_uji_dengan_nilai_di_luar_0_1": int((((raw_te < 0) | (raw_te > 1)).any(axis=1)).sum())},
        "multinomialnb": {"kelas": "sklearn.naive_bayes.MultinomialNB", "params": m.get_params(), "classes_": m.classes_.tolist(),
                          "class_count_": m.class_count_.astype(int).tolist(), "n_features_in_": int(m.n_features_in_)},
        "confusion_matrix": cm.tolist(), "target_cm": TARGET_CM[nama], "cm_drive": cm_drive,
        "selisih_cm_aktual_minus_target": (cm - np.array(TARGET_CM[nama])).tolist(),
        "metrik_persen": nilai, "prediksi_netral": int((p == "netral").sum()),
        "per_kelas": {k: {"precision": float(pk[i]), "recall": float(rk[i]), "f1": float(f1[i]), "support": int(sup[i])} for i, k in enumerate(URUT)},
        "rekap_drive": {k: float(rd[k]) for k in KOL} | {"Prediksi netral": int(rd["Prediksi netral"])},
        "validasi": cek, "status": status[nama]}
    baris.append({"Representasi": nama, "Classifier": "MultinomialNB", "Scaler": "MinMaxScaler(clip=True)", "n_uji": len(pred),
                  **{k: nilai[k] for k in KOL}, "Prediksi netral": int((p == "netral").sum()),
                  "Accuracy_target": TARGET_ACC_F1W[nama][0], "F1-weighted_target": TARGET_ACC_F1W[nama][1],
                  "Accuracy_2desimal": round(acc, 2), "F1-weighted_2desimal": round(fw * 100, 2),
                  "CM_sama_persis_target": cek["cm_sama_persis_target"], "Status": status[nama]})
    detail[nama]["_pred"] = pred

# write outputs (mode 'x')
def tulis_csv(d, path, **kw):
    with open(path, "x", encoding="utf-8-sig", newline="") as fh:
        d.to_csv(fh, **kw)

for nama in MODEL:
    if status[nama] != "LULUS":    # predictions of a model that fails validation are not given a "ready to use" file name
        OUT["pred"][nama] = OUT["pred"][nama].replace(".csv", "_GAGAL_VALIDASI.csv")
        semua_out = [p for v in OUT.values() for p in (v.values() if isinstance(v, dict) else [v])]
        assert not os.path.exists(OUT["pred"][nama])
    tulis_csv(detail[nama].pop("_pred"), OUT["pred"][nama], index=False)
    tulis_csv(pd.DataFrame(detail[nama]["confusion_matrix"], index=[f"asli_{k}" for k in URUT], columns=[f"pred_{k}" for k in URUT]),
              OUT["cm"][nama])
tulis_csv(pd.DataFrame(baris), OUT["rekap"], index=False)
with open(OUT["report"], "x", encoding="utf-8") as fh:
    fh.write("Classification report reproduksi Tahap 3 (data uji 2.438 ulasan; digits=4; zero_division=0)\n\n" + "\n".join(laporan_txt))

waktu = datetime.datetime.now().isoformat(timespec="seconds")
try:
    from threadpoolctl import threadpool_info
    blas = [{k: d.get(k) for k in ("internal_api", "version", "num_threads")} for d in threadpool_info()]
except Exception as e:                                       # additional information only
    blas = f"tidak tersedia: {e}"
with open(OUT["env"], "x", encoding="utf-8") as fh:
    fh.write(f"Waktu jalan      : {waktu}\nPlatform         : {platform.platform()}\nPython           : {sys.version}\n"
             f"numpy            : {np.__version__}\npandas           : {pd.__version__}\nscikit-learn     : {sklearn.__version__}\n"
             f"scipy            : {scipy.__version__}\nthreadpool (BLAS): {json.dumps(blas)}\n\n"
             "Catatan: versi pustaka saat RevisiNB dijalankan di Colab tidak tercatat di notebook.\n"
             "Notebook lain di Colab mencatat scikit-learn 1.6.1, numpy 2.1.3, pandas 2.2.3 (Eksperimen_Word2Vec/FastText cell 0).\n")

konfig = {"waktu": waktu, "tujuan": "Reproduksi prediksi per ulasan MultinomialNB pada embedding asli (Tahap 3)",
          "data": {"split": F_SPLIT, "md5_split": MD5_AWAL[F_SPLIT], "kolom_label": "label", "urutan_kelas": URUT,
                   "n_latih": len(tr), "n_uji": len(te), "pemilihan": "df[df['split']=='train'/'test'].reset_index(drop=True)"},
          "model": {m: {k: v for k, v in detail[m].items() if k in ("input", "scaler", "multinomialnb")} for m in MODEL},
          "random_state": "tidak dipakai: MinMaxScaler dan MultinomialNB deterministik",
          "tidak_dilakukan": ["training ulang embedding", "perubahan hyperparameter", "bootstrap", "McNemar", "Holm", "perubahan artikel"],
          "hasil": {m: {k: detail[m][k] for k in ("confusion_matrix", "target_cm", "selisih_cm_aktual_minus_target", "metrik_persen",
                                                  "prediksi_netral", "per_kelas", "rekap_drive", "validasi", "status")} for m in MODEL}}
with open(OUT["konfig"], "x", encoding="utf-8") as fh:
    json.dump(konfig, fh, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

md5_akhir = {p: md5(p) for p in INPUT}
manifest = {"waktu": waktu,
            "input_md5_sebelum": MD5_AWAL, "input_md5_sesudah": md5_akhir,
            "input_tidak_berubah": all(md5_akhir[p] == MD5_AWAL[p] for p in INPUT),
            "skrip": {os.path.abspath(__file__): md5(os.path.abspath(__file__))},
            "output": {p: md5(p) for p in semua_out if p != OUT["manifest"]}}
with open(OUT["manifest"], "x", encoding="utf-8") as fh:
    json.dump(manifest, fh, ensure_ascii=False, indent=1)

for nama in MODEL:
    print(f"{nama:9s} | CM aktual {detail[nama]['confusion_matrix']} | target {TARGET_CM[nama]} | "
          f"acc {round(detail[nama]['metrik_persen']['Accuracy'], 2)} | F1w {round(detail[nama]['metrik_persen']['F1-weighted'], 2)} | {status[nama]}")
    gagal = [k for k, v in detail[nama]["validasi"].items() if not v]
    if gagal:
        print("   syarat gagal:", gagal)
print("Input tidak berubah:", manifest["input_tidak_berubah"])
