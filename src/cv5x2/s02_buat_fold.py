"""Create and lock the 5x2 stratified fold indices (main seed 42) and the per-fold inventory of identical texts.

Inputs: the dataset loaded by umum.muat_data() (review_id, label, label_id, teks_ml).
Outputs: the fold index CSV (FOLD_PATH) with its MD5 file, ringkasan_fold.csv and teks_identik_per_fold.csv in DIR_FOLD.
Run command: python -X utf8 s02_buat_fold.py (stops if FOLD_PATH already exists).
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from umum import (DIR_FOLD, FOLD_MD5_PATH, FOLD_PATH, N_REP, RANDOM_STATE, URUTAN_LABEL, Log,
                  indeks_fold, md5_file, muat_data, muat_fold, tulis_csv_atomik)

log = Log("s02_buat_fold")
if FOLD_PATH.exists():
    raise FileExistsError(f"{FOLD_PATH} sudah ada; indeks fold terkunci dan tidak dibuat ulang.")

df = muat_data()
rskf = RepeatedStratifiedKFold(n_splits=2, n_repeats=N_REP, random_state=RANDOM_STATE)
splits = list(rskf.split(np.zeros(len(df)), df["label_id"].values))
assert len(splits) == 2 * N_REP
fd = pd.DataFrame({"review_id": df["review_id"].values, "label": df["label"].values})
for r in range(1, N_REP + 1):
    (tr1, te1), (tr2, te2) = splits[2 * (r - 1)], splits[2 * (r - 1) + 1]
    # fold 2 must be the exact reverse of fold 1
    assert np.array_equal(np.sort(tr1), np.sort(te2)) and np.array_equal(np.sort(te1), np.sort(tr2))
    paruh = np.empty(len(df), dtype=object)
    paruh[tr1], paruh[te1] = "A", "B"                      # fold 1: train A, test B
    fd[f"r{r}"] = paruh
# replications must differ from each other
for r1 in range(1, N_REP + 1):
    for r2 in range(r1 + 1, N_REP + 1):
        assert not (fd[f"r{r1}"] == fd[f"r{r2}"]).all() and not (fd[f"r{r1}"] != fd[f"r{r2}"]).all()

tulis_csv_atomik(fd, FOLD_PATH)
m = md5_file(FOLD_PATH)
with open(FOLD_MD5_PATH, "x", encoding="utf-8") as f:
    f.write(f"{m}  {FOLD_PATH.name}\n")
log("Indeks fold disimpan:", FOLD_PATH, "MD5", m)

# fold summary and identical texts (descriptive)
fd = muat_fold(df)
teks = df["teks_ml"].values
lab = df["label"].values
ringkas, identik = [], []
for r in range(1, N_REP + 1):
    for j in (1, 2):
        latih, uji = indeks_fold(fd, r, j)
        baris = {"replikasi": r, "fold": j, "n_latih": len(latih), "n_uji": len(uji)}
        for nama, idx in [("latih", latih), ("uji", uji)]:
            vc = pd.Series(lab[idx]).value_counts().reindex(URUTAN_LABEL, fill_value=0)
            for k in URUTAN_LABEL:
                baris[f"{nama}_{k}"] = int(vc[k])
        ringkas.append(baris)
        set_latih = set(teks[latih])
        ada = np.array([t in set_latih for t in teks[uji]])
        # text groups that occur in both halves and whose labels are not uniform in the union
        sub = pd.DataFrame({"teks": teks, "label": lab})
        kel_lintas = set(teks[uji][ada])
        konflik = sub[sub["teks"].isin(kel_lintas)].groupby("teks")["label"].nunique()
        b2 = {"replikasi": r, "fold": j, "n_uji": len(uji),
              "uji_teks_identik_dengan_latih": int(ada.sum()),
              "persen_uji_teks_identik": round(ada.mean() * 100, 2),
              "uji_tanpa_teks_identik": int((~ada).sum()),
              "kelompok_teks_lintas_paruh": len(kel_lintas),
              "kelompok_lintas_paruh_label_berbeda": int((konflik > 1).sum())}
        for k in URUTAN_LABEL:
            m_k = lab[uji] == k
            b2[f"identik_{k}"] = int((ada & m_k).sum())
            b2[f"persen_identik_{k}"] = round((ada & m_k).sum() / m_k.sum() * 100, 2)
        identik.append(b2)
tulis_csv_atomik(pd.DataFrame(ringkas), DIR_FOLD / "ringkasan_fold.csv")
tulis_csv_atomik(pd.DataFrame(identik), DIR_FOLD / "teks_identik_per_fold.csv")
log("\n" + pd.DataFrame(ringkas).to_string(index=False))
log("\n" + pd.DataFrame(identik).to_string(index=False))
