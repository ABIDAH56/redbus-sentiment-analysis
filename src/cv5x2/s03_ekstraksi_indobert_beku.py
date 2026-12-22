"""Re-extract frozen IndoBERT [CLS] features for the 12,189 reviews and write the cache safety evidence.

Inputs: the split dataset (paths.SPLIT) and the earlier *_X_*.npy features under paths.SEM/IndoBERT, read only for comparison.
Outputs: the feature cache (umum.CACHE_IB), its review-ID order file, and bukti_keamanan_cache_indobert.json.
Run: python -X utf8 s03_ekstraksi_indobert_beku.py (GPU recommended; IndoBERT is downloaded on first run).
The encoder is not trained and receives no labels.
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import SEM  # noqa: E402
from umum import (CACHE_IB, CACHE_IB_URUTAN, Log, md5_file, muat_data, tulis_csv_atomik,  # noqa: E402
                  tulis_json_atomik)

log = Log("s03_ekstraksi_indobert_beku")
MODEL, MAX_LEN, BATCH = "indobenchmark/indobert-base-p1", 128, 64
if CACHE_IB.exists():
    raise FileExistsError(f"{CACHE_IB} sudah ada; cache tidak ditimpa.")
torch.manual_seed(42)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = muat_data()
tr = df[df["split"] == "train"].reset_index(drop=True)
te = df[df["split"] == "test"].reset_index(drop=True)
urut = pd.concat([tr, te], ignore_index=True)              # same order as the original notebook

tok = AutoTokenizer.from_pretrained(MODEL)
bert = AutoModel.from_pretrained(MODEL).to(dev).eval()
for p in bert.parameters():
    p.requires_grad_(False)


def hash_bobot(model):
    h = hashlib.md5()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def ekstrak(teks, batch):
    out = []
    for i in range(0, len(teks), batch):
        enc = tok(list(teks[i:i + batch]), padding=True, truncation=True,
                  max_length=MAX_LEN, return_tensors="pt").to(dev)
        out.append(bert(**enc).last_hidden_state[:, 0, :].cpu().numpy())   # [CLS] token
    return np.vstack(out)


h_awal = hash_bobot(bert)
t0 = time.time()
X = ekstrak(urut["teks_ml"].tolist(), BATCH)               # text only; labels are not used
waktu = time.time() - t0
h_akhir = hash_bobot(bert)
assert X.shape == (12189, 768) and X.dtype == np.float32 and np.isfinite(X).all()
log(f"Ekstraksi selesai {waktu:.1f} detik di {dev}; hash bobot sama: {h_awal == h_akhir}")

# batch independence test: 512 random reviews extracted one by one
rng = np.random.default_rng(42)
sampel = np.sort(rng.choice(len(urut), 512, replace=False))
X1 = ekstrak(urut["teks_ml"].iloc[sampel].tolist(), 1)
selisih_batch = np.abs(X1 - X[sampel])

# compare with the earlier files (read only)
lama_dir = SEM / "IndoBERT"
X_lama = np.vstack([np.load(lama_dir / "IndoBERT_X_train.npy"), np.load(lama_dir / "IndoBERT_X_test.npy")])
urut_lama = pd.read_csv(lama_dir / "IndoBERT_urutan_review_id.csv", encoding="utf-8-sig")
assert (urut_lama["review_id"].values == urut["review_id"].values).all()
selisih_lama = np.abs(X - X_lama)
cos = (X * X_lama).sum(1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(X_lama, axis=1))

np.save(CACHE_IB, X)
tulis_csv_atomik(pd.DataFrame({"posisi": np.arange(len(urut)), "review_id": urut["review_id"],
                               "split_80_20": urut["split"]}), CACHE_IB_URUTAN)
cfg = bert.config
bukti = {
    "model": MODEL, "revisi_commit_hf": getattr(cfg, "_commit_hash", None),
    "mode": "eval + torch.no_grad + requires_grad=False (beku)", "kolom_teks": "teks_ml",
    "label_dipakai": False, "max_length": MAX_LEN, "batch": BATCH, "vektor": "last_hidden_state[:, 0, :] (768)",
    "perangkat": str(dev), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "versi": {"torch": torch.__version__, "transformers": transformers.__version__},
    "waktu_detik": waktu, "hash_bobot_sebelum": h_awal, "hash_bobot_sesudah": h_akhir,
    "bobot_tidak_berubah": h_awal == h_akhir,
    "uji_batch1_vs_batch64": {"n_sampel": len(sampel), "maks_selisih_abs": float(selisih_batch.max()),
                              "rata2_selisih_abs": float(selisih_batch.mean())},
    "pembanding_berkas_lama": {"maks_selisih_abs": float(selisih_lama.max()),
                               "rata2_selisih_abs": float(selisih_lama.mean()),
                               "kosinus_min": float(cos.min()), "kosinus_rata2": float(cos.mean())},
    "md5_cache": md5_file(CACHE_IB), "md5_urutan": md5_file(CACHE_IB_URUTAN),
}
tulis_json_atomik(bukti, CACHE_IB.parent / "bukti_keamanan_cache_indobert.json")
log(bukti)
