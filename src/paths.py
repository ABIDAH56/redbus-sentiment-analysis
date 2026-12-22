"""Shared locations. Set REDBUS_BASE_DIR to use a data folder outside the repository."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE_DIR = Path(os.environ.get("REDBUS_BASE_DIR", REPO / "data")).resolve()
OUT_DIR = BASE_DIR / "hasil_penelitian"
SPLIT = OUT_DIR / "07_dataset_split.csv"
SEM = OUT_DIR / "semantik"
REKAP = OUT_DIR / "rekap_perbandingan_lengkap"
MNB_DIR = OUT_DIR / "reproduksi_mnb"
STAT_DIR = OUT_DIR / "statistik"
CV_DIR = OUT_DIR / "cv5x2"
PRED = {
    "Unigram_prediksi.csv": OUT_DIR / "ngram/Unigram/Unigram_prediksi.csv",
    "Word2Vec_prediksi.csv": SEM / "Word2Vec/Word2Vec_prediksi.csv",
    "FastText_prediksi.csv": SEM / "FastText/FastText_prediksi.csv",
    "IndoBERT_prediksi.csv": SEM / "IndoBERT/IndoBERT_prediksi.csv",
    "FT_prediksi.csv": OUT_DIR / "indobert_finetune/FT_prediksi.csv",
}


def require(paths, hint):
    """Raise FileNotFoundError naming every missing path and what creates it."""
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("Missing input:\n  " + "\n  ".join(missing) + f"\nCreate it with: {hint}")
