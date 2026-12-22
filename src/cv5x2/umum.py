"""Shared functions and constants for the Dietterich 5x2cv experiment on redBus app reviews.

Inputs: the split dataset (paths.SPLIT), and the fold index and IndoBERT feature cache under paths.CV_DIR.
Outputs: none on import; the other scripts in this folder write their results under paths.CV_DIR.
Run: not run on its own; imported by the scripts in this folder.
Model settings follow the repository notebooks (03 to 07 in notebooks/) and the article.
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import CV_DIR, SPLIT  # noqa: E402

AKAR = CV_DIR
DATA_PATH = SPLIT
DATA_MD5 = "81dbada792ef8c1485ced0748421f328"

DIR_FOLD = AKAR / "02_INDEKS_FOLD"
DIR_CACHE = AKAR / "03_CACHE_FITUR"
DIR_KESETARAAN = AKAR / "04_UJI_KESETARAAN"
DIR_PRED = AKAR / "05_PREDIKSI_5X2CV"
DIR_EVAL = AKAR / "06_EVALUASI"
DIR_STAT = AKAR / "07_UJI_STATISTIK"
DIR_LOG = AKAR / "08_LOG"
DIR_CKPT = AKAR / "09_CHECKPOINT_INDOBERT"
for _dir in (DIR_FOLD, DIR_CACHE, DIR_KESETARAAN, DIR_PRED, DIR_EVAL, DIR_STAT, DIR_LOG, DIR_CKPT):
    _dir.mkdir(parents=True, exist_ok=True)

FOLD_PATH = DIR_FOLD / "indeks_fold_5x2.csv"
FOLD_MD5_PATH = DIR_FOLD / "MD5_indeks_fold.txt"
CACHE_IB = DIR_CACHE / "indobert_cls_beku.npy"
CACHE_IB_URUTAN = DIR_CACHE / "indobert_cls_beku_urutan_review_id.csv"

RANDOM_STATE = 42
N_REP, N_FOLD = 5, 2
URUTAN_LABEL = ["negatif", "netral", "positif"]
LABEL2ID = {lab: i for i, lab in enumerate(URUTAN_LABEL)}
ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}

MODEL = {
    "tfidf_mnb": "TF-IDF + MultinomialNB",
    "tfidf_svc": "TF-IDF + LinearSVC",
    "w2v_mnb": "Word2Vec + MultinomialNB",
    "w2v_svc": "Word2Vec + LinearSVC",
    "ft_mnb": "FastText + MultinomialNB",
    "ft_svc": "FastText + LinearSVC",
    "ib_mnb": "IndoBERT + MultinomialNB",
    "ib_svc": "IndoBERT + LinearSVC",
    "ib_ft": "Fine-tuned IndoBERT",
}
KELOMPOK = {  # models that share a representation within one fold
    "tfidf": ["tfidf_mnb", "tfidf_svc"],
    "w2v": ["w2v_mnb", "w2v_svc"],
    "ft": ["ft_mnb", "ft_svc"],
    "ib": ["ib_mnb", "ib_svc"],
    "finetune": ["ib_ft"],
}
# (code, model 1, model 2, Holm family, exploratory), ordered as in Table 8
PASANGAN = [
    ("a", "tfidf_mnb", "tfidf_svc", "awal_k4", False),
    ("b", "tfidf_svc", "w2v_svc", "awal_k4", True),
    ("c", "ib_svc", "ib_ft", "awal_k4", False),
    ("d", "ib_ft", "tfidf_svc", "awal_k4", True),
    ("e", "w2v_mnb", "w2v_svc", "tambahan_k3", True),
    ("f", "ft_mnb", "ft_svc", "tambahan_k3", True),
    ("g", "ib_mnb", "ib_svc", "tambahan_k3", True),
]
PARAM_EMB = dict(vector_size=100, window=5, min_count=5, sg=0, epochs=5, workers=1, seed=RANDOM_STATE)
PARAM_SVC = dict(C=1.0, max_iter=10000, random_state=RANDOM_STATE)


# file utilities
def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def tulis_csv_atomik(df, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def tulis_json_atomik(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)
    os.replace(tmp, path)


def tulis_baru(path, isi, mode="w"):
    """Write a new file; fail if it already exists (never overwrite)."""
    with open(path, "x" if mode == "w" else "xb", **({"encoding": "utf-8"} if mode == "w" else {})) as f:
        f.write(isi)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


class Log:
    def __init__(self, nama):
        DIR_LOG.mkdir(exist_ok=True)
        self.path = DIR_LOG / f"{nama}.log"

    def __call__(self, *pesan):
        baris = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] " + " ".join(str(p) for p in pesan)
        print(baris, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(baris + "\n")


# data and folds
def muat_data(cek_md5=True):
    if cek_md5:
        m = md5_file(DATA_PATH)
        if m != DATA_MD5:
            raise RuntimeError(f"MD5 dataset berubah: {m} != {DATA_MD5}")
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig", keep_default_na=False, na_values=[""])
    df["teks_ml"] = df["teks_ml"].fillna("").astype(str)
    assert len(df) == 12189, len(df)
    assert df["review_id"].is_unique
    assert (df["label"].map(LABEL2ID) == df["label_id"]).all()
    assert (df["teks_ml"].str.strip() != "").all()
    assert df["label"].value_counts().reindex(URUTAN_LABEL).tolist() == [3576, 602, 8011]
    tr = df[df["split"] == "train"]
    te = df[df["split"] == "test"]
    assert tr["label"].value_counts().reindex(URUTAN_LABEL).tolist() == [2861, 481, 6409]
    assert te["label"].value_counts().reindex(URUTAN_LABEL).tolist() == [715, 121, 1602]
    return df


def muat_fold(df):
    tercatat = FOLD_MD5_PATH.read_text(encoding="utf-8").split()[0]
    m = md5_file(FOLD_PATH)
    if m != tercatat:
        raise RuntimeError(f"MD5 indeks fold berubah: {m} != {tercatat}")
    fd = pd.read_csv(FOLD_PATH, encoding="utf-8-sig")
    assert (fd["review_id"].values == df["review_id"].values).all(), "urutan review_id fold != dataset"
    return fd


def indeks_fold(fd, r, j):
    """Positional indices (file order) of the training and test data for replication r, fold j."""
    paruh = fd[f"r{r}"].values
    a, b = np.flatnonzero(paruh == "A"), np.flatnonzero(paruh == "B")
    latih, uji = (a, b) if j == 1 else (b, a)
    assert len(np.intersect1d(latih, uji)) == 0 and len(latih) + len(uji) == len(fd)
    return latih, uji


# metrics
def metrik(y_true, y_pred):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fw = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[2]
    return {"n_uji": int(len(y_true)), "n_benar": int((y_true == y_pred).sum()),
            "accuracy": float(accuracy_score(y_true, y_pred)), "f1_weighted": float(fw),
            "prediksi_netral": int((y_pred == "netral").sum())}


# classical models
def _tokenizer():
    from sklearn.feature_extraction.text import CountVectorizer
    return CountVectorizer().build_analyzer()


def _linearsvc_fit(X, y):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.svm import LinearSVC
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        t0 = time.time()
        m = LinearSVC(**PARAM_SVC).fit(X, y)
        waktu = time.time() - t0
    konvergen = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    return m, konvergen, waktu


def jalankan_tfidf(teks_tr, y_tr, teks_te):
    """TF-IDF unigram (fitted on training data only) + MNB(alpha=1) and LinearSVC."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    vec = TfidfVectorizer(ngram_range=(1, 1))
    X_tr = vec.fit_transform(teks_tr)
    X_te = vec.transform(teks_te)
    t0 = time.time()
    mnb = MultinomialNB(alpha=1.0).fit(X_tr, y_tr)
    w_mnb = time.time() - t0
    svc, konv, w_svc = _linearsvc_fit(X_tr, y_tr)
    pred = {"tfidf_mnb": mnb.predict(X_te), "tfidf_svc": svc.predict(X_te)}
    info = {"jumlah_fitur": len(vec.vocabulary_), "vektor_kosong_uji": int((X_te.getnnz(axis=1) == 0).sum()),
            "waktu_latih_detik": {"tfidf_mnb": w_mnb, "tfidf_svc": w_svc},
            "konvergen": {"tfidf_svc": konv}}
    return pred, info


def latih_embedding(jenis, token_tr):
    from gensim.models import FastText, Word2Vec
    kelas = {"w2v": Word2Vec, "ft": FastText}[jenis]
    t0 = time.time()
    model = kelas(sentences=token_tr, **PARAM_EMB)
    return model.wv, time.time() - t0


def vektor_dokumen(jenis, kv, daftar_token):
    vocab = set(kv.key_to_index)
    baris = []
    for tokens in daftar_token:
        if jenis == "w2v":
            vs = [kv[w] for w in tokens if w in vocab]     # OOV words are skipped
        else:
            vs = [kv[w] for w in tokens]                   # FastText: subwords for OOV words
        baris.append(np.mean(vs, axis=0) if vs else np.zeros(kv.vector_size, dtype=np.float32))
    return np.vstack(baris).astype(np.float64)


def klasifikasi_vektor(prefix, X_tr, y_tr, X_te):
    """MinMaxScaler(clip=True) + MNB, and LinearSVC without scaling (as in the notebooks)."""
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import MinMaxScaler
    t0 = time.time()
    sc = MinMaxScaler(clip=True).fit(X_tr)                 # scaling is fitted on training data only
    mnb = MultinomialNB().fit(sc.transform(X_tr), y_tr)
    w_mnb = time.time() - t0
    svc, konv, w_svc = _linearsvc_fit(X_tr, y_tr)
    pred = {f"{prefix}_mnb": mnb.predict(sc.transform(X_te)), f"{prefix}_svc": svc.predict(X_te)}
    info = {"waktu_latih_detik": {f"{prefix}_mnb": w_mnb, f"{prefix}_svc": w_svc},
            "konvergen": {f"{prefix}_svc": konv}}
    return pred, info


def jalankan_embedding(jenis, teks_tr, y_tr, teks_te, kembalikan_X=False):
    tok = _tokenizer()
    token_tr = [tok(t) for t in teks_tr]
    token_te = [tok(t) for t in teks_te]
    kv, waktu_emb = latih_embedding(jenis, token_tr)
    X_tr = vektor_dokumen(jenis, kv, token_tr)
    X_te = vektor_dokumen(jenis, kv, token_te)
    assert np.isfinite(X_tr).all() and np.isfinite(X_te).all()
    pred, info = klasifikasi_vektor(jenis, X_tr, y_tr, X_te)
    info.update({"ukuran_kosakata": len(kv.key_to_index), "waktu_latih_embedding_detik": waktu_emb,
                 "vektor_nol_latih": int((np.linalg.norm(X_tr, axis=1) == 0).sum()),
                 "vektor_nol_uji": int((np.linalg.norm(X_te, axis=1) == 0).sum())})
    if kembalikan_X:
        return pred, info, X_tr, X_te
    return pred, info


def muat_cache_indobert(df):
    X = np.load(CACHE_IB)
    urut = pd.read_csv(CACHE_IB_URUTAN, encoding="utf-8-sig")
    posisi = pd.Series(np.arange(len(urut)), index=urut["review_id"].values)
    X_df = X[posisi.loc[df["review_id"].values].values]      # reordered back to the dataset order
    assert X_df.shape == (len(df), 768) and X_df.dtype == np.float32
    return X_df


def simpan_prediksi(path, review_id, y_true, y_pred):
    tulis_csv_atomik(pd.DataFrame({"review_id": review_id, "y_true": y_true, "y_pred": y_pred}), path)
