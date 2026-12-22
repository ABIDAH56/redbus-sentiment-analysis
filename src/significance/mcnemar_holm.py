"""Exact McNemar tests with Holm correction for the families F1 (k=4), F2 (k=3) and F7 (k=7).

Inputs: 07_dataset_split.csv, the prediction CSVs of notebooks 03-06 and the outputs of reproduce_mnb_predictions.py and mcnemar_bootstrap.py.
Outputs: CSV, JSON and logs in statistik/mcnemar_holm/ (existing files are not overwritten).
Run: python src/significance/mcnemar_holm.py

Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import STAT_DIR, MNB_DIR, SPLIT, PRED
import os, io, sys, json, math, hashlib, platform, datetime
from fractions import Fraction
import numpy as np, pandas as pd, scipy, sklearn
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

OUTD = str(STAT_DIR / "mcnemar_holm")
for _d in ("hasil", "log"):
    os.makedirs(os.path.join(OUTD, _d), exist_ok=True)
PRED_BARU = str(MNB_DIR / "prediksi")
STAT = str(STAT_DIR)
F_SKRIP_ASLI = str(Path(__file__).resolve().parent / "mcnemar_bootstrap.py"); F_HASIL_LAMA = os.path.join(STAT, "mcnemar_hasil.csv")
F_ENV_LAMA = os.path.join(STAT, "mcnemar_bootstrap_lingkungan.json")
F_SPLIT = str(SPLIT)
F_MANIFEST3 = str(MNB_DIR / "log" / "manifest_md5.json")
URUT = ["negatif", "netral", "positif"]; ALFA = 0.05; N = 2438
rd = dict(encoding="utf-8-sig", keep_default_na=False, na_values=[""])
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()

MODEL = {  # model: (file, label column, prediction column)
    "TF-IDF Unigram + MultinomialNB": (str(PRED["Unigram_prediksi.csv"]), "label", "pred_Naive_Bayes"),
    "TF-IDF Unigram + LinearSVC": (str(PRED["Unigram_prediksi.csv"]), "label", "pred_SVM"),
    "Word2Vec + LinearSVC": (str(PRED["Word2Vec_prediksi.csv"]), "label", "pred_LinearSVC"),
    "FastText + LinearSVC": (str(PRED["FastText_prediksi.csv"]), "label", "pred_LinearSVC"),
    "IndoBERT + LinearSVC": (str(PRED["IndoBERT_prediksi.csv"]), "label", "pred_LinearSVC"),
    "IndoBERT + Fine-tuning": (str(PRED["FT_prediksi.csv"]), "label", "pred_FineTuning"),
    "Word2Vec + MultinomialNB": (os.path.join(PRED_BARU, "Word2Vec_MultinomialNB_prediksi.csv"), "y_true", "y_pred"),
    "FastText + MultinomialNB": (os.path.join(PRED_BARU, "FastText_MultinomialNB_prediksi.csv"), "y_true", "y_pred"),
    "IndoBERT + MultinomialNB": (os.path.join(PRED_BARU, "IndoBERT_MultinomialNB_prediksi.csv"), "y_true", "y_pred"),
}
TABEL5 = {"TF-IDF Unigram + MultinomialNB": (87.00, 84.90), "TF-IDF Unigram + LinearSVC": (87.24, 85.84),
          "Word2Vec + LinearSVC": (84.66, 82.66), "FastText + LinearSVC": (84.17, 82.13),
          "IndoBERT + LinearSVC": (86.83, 85.97), "IndoBERT + Fine-tuning": (89.01, 88.15),
          "Word2Vec + MultinomialNB": (83.02, 81.12), "FastText + MultinomialNB": (83.14, 81.09),
          "IndoBERT + MultinomialNB": (72.81, 72.62)}
F1 = [("(a)", "TF-IDF Unigram + MultinomialNB", "TF-IDF Unigram + LinearSVC", "konfirmatori"),
      ("(b)", "TF-IDF Unigram + LinearSVC", "Word2Vec + LinearSVC", "eksploratif"),
      ("(c)", "IndoBERT + LinearSVC", "IndoBERT + Fine-tuning", "konfirmatori"),
      ("(d)", "IndoBERT + Fine-tuning", "TF-IDF Unigram + LinearSVC", "eksploratif")]
F2 = [("(e)", "Word2Vec + MultinomialNB", "Word2Vec + LinearSVC", "eksploratif pascareproduksi"),
      ("(f)", "FastText + MultinomialNB", "FastText + LinearSVC", "eksploratif pascareproduksi"),
      ("(g)", "IndoBERT + MultinomialNB", "IndoBERT + LinearSVC", "eksploratif pascareproduksi")]

OUT = {"f1": os.path.join(OUTD, "hasil", "mcnemar_F1_keluarga_awal_verifikasi.csv"),
       "f2": os.path.join(OUTD, "hasil", "mcnemar_F2_keluarga_tambahan.csv"),
       "f7": os.path.join(OUTD, "hasil", "mcnemar_F7_sensitivitas_7_hipotesis.csv"),
       "detail": os.path.join(OUTD, "hasil", "mcnemar_detail_tahap5b.json"),
       "konfig": os.path.join(OUTD, "log", "konfigurasi_mcnemar_holm.json"),
       "env": os.path.join(OUTD, "log", "environment.txt"),
       "manifest": os.path.join(OUTD, "log", "manifest_md5.json")}
assert not [p for p in OUT.values() if os.path.exists(p)], "File output sudah ada; tidak ditimpa."

INPUT = sorted({v[0] for v in MODEL.values()} | {F_SKRIP_ASLI, F_HASIL_LAMA, F_ENV_LAMA, F_SPLIT, F_MANIFEST3})
M0 = {f: md5(f) for f in INPUT}

# Stage I: checks (before any test)
gagal = []
def cek(kondisi, pesan):
    if not bool(kondisi):
        gagal.append(pesan)
    return bool(kondisi)

env_lama = json.load(open(F_ENV_LAMA, encoding="utf-8"))
man3 = json.load(open(F_MANIFEST3, encoding="utf-8"))
md5_tahap3 = {os.path.basename(k): v for k, v in man3["output"].items() if k.endswith("_prediksi.csv")}

s = pd.read_csv(F_SPLIT, **rd); te = s[s["split"] == "test"].reset_index(drop=True)
ref = pd.read_csv(str(PRED["Unigram_prediksi.csv"]), **rd)
y = ref["label"].to_numpy()
cek((ref["review_id"].values == te["review_id"].values).all() and (y == te["label"].values).all(), "acuan Unigram != split uji")
P, PEMERIKSAAN = {}, {}
for m, (f, kl, kp) in MODEL.items():
    d = pd.read_csv(f, **rd); nf = os.path.basename(f)
    r = {"file": f, "kolom_prediksi": kp, "md5": M0[f]}
    if m.endswith("MultinomialNB") and not m.startswith("TF-IDF"):
        r["sumber_file_MultinomialNB_tahap3"] = cek(nf.endswith("_MultinomialNB_prediksi.csv") and kp == "y_pred", f"{m}: bukan file MNB Tahap 3")
        r["md5_sama_manifest_tahap3"] = cek(md5_tahap3.get(nf) == M0[f], f"{m}: MD5 beda dari manifest Tahap 3")
        r["kolom_tepat_review_id_y_true_y_pred"] = cek(list(d.columns) == ["review_id", "y_true", "y_pred"], f"{m}: kolom file")
    else:
        r["md5_sama_yang_dipakai_mcnemar_lama"] = cek(env_lama["md5_sumber"].get(nf) == M0[f], f"{m}: MD5 beda dari McNemar lama")
    r["baris_2438"] = cek(len(d) == N, f"{m}: jumlah baris")
    r["review_id_unik"] = cek(d["review_id"].is_unique, f"{m}: review_id tidak unik")
    r["review_id_urutan_sama_acuan"] = cek((d["review_id"].values == ref["review_id"].values).all(), f"{m}: urutan review_id")
    r["label_aktual_sama_acuan"] = cek((d[kl].values == y).all(), f"{m}: y_true/label")
    r["prediksi_tanpa_kosong"] = cek(d[kp].notna().all() and (d[kp].astype(str) != "").all(), f"{m}: prediksi kosong")
    r["prediksi_kelas_sah"] = cek(set(d[kp]) <= set(URUT), f"{m}: kelas tidak sah")
    p = d[kp].to_numpy(); P[m] = p
    acc = accuracy_score(y, p) * 100
    f1w = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)[2] * 100
    r["accuracy_pct"], r["f1_weighted_pct"], r["n_benar"] = acc, f1w, int((p == y).sum())
    r["sama_tabel5_2desimal"] = cek((round(acc, 2), round(f1w, 2)) == TABEL5[m], f"{m}: accuracy/F1w != Tabel 5")
    PEMERIKSAAN[m] = r

if gagal:   # stop before computing any test
    print("PEMERIKSAAN GAGAL, uji tidak dijalankan:", gagal)
    sys.exit(1)

# Stage II: tests
benar = {m: (p == y) for m, p in P.items()}

def mcnemar(m1, m2):   # = the pairwise computation in mcnemar_bootstrap.py
    b1, b2 = benar[m1], benar[m2]
    n11, n00 = int((b1 & b2).sum()), int((~b1 & ~b2).sum())
    n10, n01 = int((b1 & ~b2).sum()), int((~b1 & b2).sum())
    assert n11 + n00 + n10 + n01 == len(y)
    p = binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue if n10 + n01 > 0 else 1.0
    return n11, n00, n10, n01, float(p)

def p_eksak_fraction(n10, n01):   # independent verification: 2*P(X<=min) for Bin(n, 1/2), capped at 1
    n = n10 + n01
    if n == 0:
        return Fraction(1)
    ekor = sum(math.comb(n, i) for i in range(min(n10, n01) + 1))
    return min(Fraction(1), Fraction(2 * ekor, 2 ** n))

def holm_asli(pv):   # = the Holm step in mcnemar_bootstrap.py
    pv = np.asarray(pv, float); urut = np.argsort(pv); k = len(pv); adj = np.empty(k); run = 0.0
    for i, j in enumerate(urut):
        run = max(run, min(1.0, (k - i) * pv[j])); adj[j] = run
    return adj

def holm_independen(pv):   # formula: adj_(i) = max_{j<=i} min(1, (k-j+1) p_(j)); plus the sequential rejection rule
    k = len(pv); idx = sorted(range(k), key=lambda t: (pv[t], t))
    adj = [0.0] * k
    for pos, t in enumerate(idx):
        adj[t] = max(min(1.0, (k - j) * pv[idx[j]]) for j in range(pos + 1))
    tolak = [False] * k
    for pos, t in enumerate(idx):
        if pv[t] <= ALFA / (k - pos):
            tolak[t] = True
        else:
            break
    return adj, tolak

def keluarga(daftar, nama_kel, raw_cache):
    rows = []
    for kode, m1, m2, sifat in daftar:
        if kode not in raw_cache:
            raw_cache[kode] = mcnemar(m1, m2)
        n11, n00, n10, n01, p = raw_cache[kode]
        pf = p_eksak_fraction(n10, n01)
        rows.append({"keluarga": nama_kel, "k": len(daftar), "pasangan": kode, "model_1": m1, "model_2": m2, "sifat": sifat,
                     "prediksi_model_1": f"{os.path.basename(MODEL[m1][0])}:{MODEL[m1][2]}",
                     "prediksi_model_2": f"{os.path.basename(MODEL[m2][0])}:{MODEL[m2][2]}",
                     "sama_benar": n11, "sama_salah": n00, "m1_benar_m2_salah": n10, "m1_salah_m2_benar": n01,
                     "total_diskordan": n10 + n01,
                     "accuracy_model_1_pct": PEMERIKSAAN[m1]["accuracy_pct"], "accuracy_model_2_pct": PEMERIKSAAN[m2]["accuracy_pct"],
                     "p_eksak_dua_sisi": p, "_p_fraction": pf})
    pv = [r["p_eksak_dua_sisi"] for r in rows]
    a1 = holm_asli(pv); a2, tolak = holm_independen(pv)
    for i, r in enumerate(rows):
        r["p_holm"] = float(a1[i]); r["signifikan_holm_0.05"] = bool(a1[i] < ALFA)
        pf = r.pop("_p_fraction")
        r["_verif"] = {"p_binomtest_sama_p_eksak_fraction": (abs(r["p_eksak_dua_sisi"] - float(pf)) <= 1e-12 * max(float(pf), 1e-300)) or r["p_eksak_dua_sisi"] == float(pf),
                       "p_eksak_fraction_float": float(pf),
                       "holm_asli_sama_holm_independen": abs(a1[i] - a2[i]) <= 1e-15 * max(a2[i], 1e-300) or a1[i] == a2[i],
                       "keputusan_sama_aturan_penolakan_berurutan": bool(a1[i] < ALFA) == tolak[i],
                       "n_benar_m1_konsisten": r["sama_benar"] + r["m1_benar_m2_salah"] == PEMERIKSAAN[r["model_1"]]["n_benar"],
                       "n_benar_m2_konsisten": r["sama_benar"] + r["m1_salah_m2_benar"] == PEMERIKSAAN[r["model_2"]]["n_benar"],
                       "p_holm_tidak_tepat_0.05": a1[i] != ALFA}
    return rows

raw = {}
R1 = keluarga(F1, "F1 keluarga awal (verifikasi)", raw)
R2 = keluarga(F2, "F2 keluarga tambahan", raw)
R7 = keluarga(F1 + F2, "F7 sensitivitas", raw)

# verify F1 against the earlier results (read with round_trip so the float comparison is exact)
lama = pd.read_csv(F_HASIL_LAMA, encoding="utf-8-sig", float_precision="round_trip").set_index("pasangan")
verif_f1 = {}
for r in R1:
    L = lama.loc[r["pasangan"]]
    verif_f1[r["pasangan"]] = {
        "model_sama": (L["model_1"], L["model_2"], L["sifat"]) == (r["model_1"], r["model_2"], r["sifat"]),
        "kontingensi_sama": [int(L[c]) for c in ("sama_benar", "sama_salah", "m1_benar_m2_salah", "m1_salah_m2_benar")]
                            == [r["sama_benar"], r["sama_salah"], r["m1_benar_m2_salah"], r["m1_salah_m2_benar"]],
        "p_mentah_identik": float(L["p_eksak_dua_sisi"]) == r["p_eksak_dua_sisi"],
        "p_holm_identik": float(L["p_holm"]) == r["p_holm"],
        "keputusan_sama": bool(L["signifikan_holm_0.05"]) == r["signifikan_holm_0.05"],
        "selisih_p_mentah": abs(float(L["p_eksak_dua_sisi"]) - r["p_eksak_dua_sisi"]),
        "selisih_p_holm": abs(float(L["p_holm"]) - r["p_holm"])}
f1_identik = all(v["model_sama"] and v["kontingensi_sama"] and v["p_mentah_identik"] and v["p_holm_identik"] and v["keputusan_sama"]
                 for v in verif_f1.values())

# stability of the decisions between the main families and F7
utama = {r["pasangan"]: r for r in R1 + R2}
stabil = {}
for r in R7:
    u = utama[r["pasangan"]]
    stabil[r["pasangan"]] = {"keluarga_utama": u["keluarga"], "k_utama": u["k"], "p_holm_utama": u["p_holm"],
                             "signifikan_utama": u["signifikan_holm_0.05"], "p_holm_k7": r["p_holm"],
                             "signifikan_k7": r["signifikan_holm_0.05"],
                             "status": "stabil" if u["signifikan_holm_0.05"] == r["signifikan_holm_0.05"] else "TIDAK STABIL",
                             "p_holm_k7_ge_utama": r["p_holm"] >= u["p_holm"]}

verif_semua = all(all(v for k, v in r["_verif"].items() if k != "p_eksak_fraction_float") for r in R1 + R2 + R7)
if not (verif_semua and f1_identik):   # implementation mismatch: stop, write no results
    print("VERIFIKASI IMPLEMENTASI GAGAL; tidak ada file hasil yang ditulis.")
    print("F1 vs hasil lama:", json.dumps(verif_f1, ensure_ascii=False, default=str))
    for r in R1 + R2 + R7:
        print(r["keluarga"], r["pasangan"], {k: v for k, v in r["_verif"].items() if v is not True})
    sys.exit(2)

# Stage III: write (serialize first)
JS = dict(ensure_ascii=False, indent=1, allow_nan=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
def csv_txt(rows):
    b = io.StringIO(); pd.DataFrame([{k: v for k, v in r.items() if k != "_verif"} for r in rows]).to_csv(b, index=False); return b.getvalue()
waktu = datetime.datetime.now().isoformat(timespec="seconds")
TXT = {"f1": csv_txt(R1), "f2": csv_txt(R2), "f7": csv_txt(R7)}
TXT["detail"] = json.dumps({"waktu": waktu, "pemeriksaan_data": PEMERIKSAAN,
                            "F1": R1, "F2": R2, "F7": R7, "verifikasi_F1_terhadap_mcnemar_hasil_csv": verif_f1,
                            "F1_identik_dengan_hasil_lama": f1_identik, "stabilitas_keputusan_utama_vs_k7": stabil,
                            "semua_verifikasi_implementasi_lulus": verif_semua}, **JS)
TXT["konfig"] = json.dumps({"waktu": waktu, "keputusan_pengguna": "Alternatif 1B; F2 tepat 3 pasangan; sensitivitas k=7; tidak ada pasangan lain; tidak ada uji subset Tabel 9",
                            "metode_sumber": {"file": F_SKRIP_ASLI, "md5": M0[F_SKRIP_ASLI], "baris": "50, 64-78"},
                            "uji": "McNemar eksak: scipy.stats.binomtest(n10, n10+n01, 0.5, alternative='two-sided'); p=1 bila tidak ada diskordan",
                            "holm": "step-down, monoton, dibatasi 1; signifikan bila p_holm < 0.05 (operator sama dengan skrip asli)",
                            "alfa": ALFA, "keluarga": {"F1": [x[0] for x in F1], "F2": [x[0] for x in F2], "F7": [x[0] for x in F1 + F2]},
                            "definisi_benar": "prediksi == label aktual (Unigram_prediksi.csv: label)",
                            "verifikasi_independen": ["p eksak via Fraction/math.comb", "Holm implementasi kedua + aturan penolakan berurutan",
                                                      "F1 dibandingkan dengan mcnemar_hasil.csv"],
                            "statsmodels": "tidak terpasang; tidak dipasang",
                            "tidak_dilakukan": ["pasangan lain", "uji subset Tabel 9", "perubahan hasil lama", "perubahan artikel/Tabel 8"]}, **JS)
TXT["env"] = (f"Waktu jalan  : {waktu}\nPlatform     : {platform.platform()}\nPython       : {sys.version}\nnumpy        : {np.__version__}\n"
              f"pandas       : {pd.__version__}\nscipy        : {scipy.__version__}\nscikit-learn : {sklearn.__version__}\n\n"
              f"McNemar lama (08_REV3): Python {env_lama['python']}, numpy {env_lama['numpy']}, scipy {env_lama['scipy']}, "
              f"scikit-learn {env_lama['scikit-learn']}, pandas {env_lama['pandas']}.\n")
for k in ("f1", "f2", "f7"):
    with open(OUT[k], "x", encoding="utf-8-sig", newline="") as fh:
        fh.write(TXT[k])
for k in ("detail", "konfig", "env"):
    with open(OUT[k], "x", encoding="utf-8", newline="") as fh:
        fh.write(TXT[k])
M1 = {f: md5(f) for f in INPUT}
with open(OUT["manifest"], "x", encoding="utf-8", newline="") as fh:
    fh.write(json.dumps({"waktu": waktu, "input_md5_sebelum": M0, "input_md5_sesudah": M1,
                         "input_tidak_berubah": M0 == M1, "skrip": {os.path.abspath(__file__): md5(os.path.abspath(__file__))},
                         "output": {p: md5(p) for k, p in OUT.items() if k != "manifest"}}, **JS))

sys.stdout.reconfigure(encoding="utf-8")
print("Pemeriksaan data: semua lulus")
print("F1 identik dengan mcnemar_hasil.csv:", f1_identik, "| verifikasi implementasi:", verif_semua, "| input tidak berubah:", M0 == M1)
for nama, R in (("F1 (k=4)", R1), ("F2 (k=3)", R2), ("F7 (k=7)", R7)):
    print(nama)
    for r in R:
        print(f"  {r['pasangan']} {r['model_1']:28s} vs {r['model_2']:28s} n10={r['m1_benar_m2_salah']:4d} n01={r['m1_salah_m2_benar']:4d} "
              f"p={r['p_eksak_dua_sisi']:.6e} p_holm={r['p_holm']:.6e} sig={r['signifikan_holm_0.05']}")
print("Stabilitas:", {k: v["status"] for k, v in stabil.items()})
