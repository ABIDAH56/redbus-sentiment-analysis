"""Apply the pre-specified equivalence criteria and write the gate KEPUTUSAN_KESETARAAN.json.

Inputs: kesetaraan_klasik.csv and kesetaraan_klasik_info.json (from s04), and finetune/SELESAI.json, all under paths.CV_DIR/04_UJI_KESETARAAN.
Outputs: TABEL_KESETARAAN.csv and KEPUTUSAN_KESETARAAN.json in the same folder.
Run: python -X utf8 s04b_keputusan_kesetaraan.py (run s04 and the fine-tuning script first).
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import json

import pandas as pd

from umum import DIR_KESETARAAN, MODEL, Log, tulis_csv_atomik, tulis_json_atomik

log = Log("s04b_keputusan_kesetaraan")
TABEL5 = {  # article Table 5 (accuracy, F1-weighted, %)
    "tfidf_mnb": (87.00, 84.90), "w2v_mnb": (83.02, 81.12), "ft_mnb": (83.14, 81.09), "ib_mnb": (72.81, 72.62),
    "tfidf_svc": (87.24, 85.84), "w2v_svc": (84.66, 82.66), "ft_svc": (84.17, 82.13), "ib_svc": (86.83, 85.97),
    "ib_ft": (89.01, 88.15)}
TOL = {"tfidf": 0.0, "w2v": 0.50, "ft": 0.50, "ib": 0.30, "ib_ft": 1.00}

kl = pd.read_csv(DIR_KESETARAAN / "kesetaraan_klasik.csv", encoding="utf-8-sig").set_index("model")
info = json.loads((DIR_KESETARAAN / "kesetaraan_klasik_info.json").read_text(encoding="utf-8"))
ft = json.loads((DIR_KESETARAAN / "finetune" / "SELESAI.json").read_text(encoding="utf-8"))
ip, vek = info["info_pipeline"], info["perbandingan_vektor"]

baris = []
for kunci in MODEL:
    grup = "ib_ft" if kunci == "ib_ft" else kunci.split("_")[0]
    acc_ref, f1_ref = TABEL5[kunci]
    if kunci == "ib_ft":
        acc, f1w = ft["metrik_uji"]["accuracy"] * 100, ft["metrik_uji"]["f1_weighted"] * 100
        sama = ft["kesamaan_prediksi_dengan_asli_persen"]
    else:
        acc, f1w, sama = kl.loc[kunci, "accuracy_baru"], kl.loc[kunci, "f1w_baru"], kl.loc[kunci, "kesamaan_prediksi_persen"]
    d_acc, d_f1 = acc - acc_ref, f1w - f1_ref
    cek = {}
    if grup == "tfidf":
        cek["prediksi_100%_identik"] = sama == 100.0
        cek["accuracy_2_desimal_sama"] = round(acc, 2) == acc_ref
        cek["f1w_2_desimal_sama"] = round(f1w, 2) == f1_ref
        cek["jumlah_fitur_5736"] = ip["tfidf"]["jumlah_fitur"] == 5736
        cek["vektor_kosong_uji_23"] = ip["tfidf"]["vektor_kosong_uji"] == 23
    else:
        cek["selisih_accuracy_dalam_toleransi"] = abs(d_acc) <= TOL[grup] + 1e-9
        cek["selisih_f1w_dalam_toleransi"] = abs(d_f1) <= TOL[grup] + 1e-9
    if grup in ("w2v", "ft"):
        cek["kosakata_1266"] = ip[grup]["ukuran_kosakata"] == 1266
        cek["vektor_nol_uji_sesuai"] = ip[grup]["vektor_nol_uji"] == {"w2v": 37, "ft": 0}[grup]
        if max(vek[grup].values()) <= 1e-6:
            cek["vektor_identik_maka_prediksi_identik"] = sama == 100.0
    if kunci.endswith("_svc"):
        cek["linearsvc_konvergen"] = bool(ip[grup]["konvergen"][kunci])
    cek = {k: bool(v) for k, v in cek.items()}
    baris.append({"model": kunci, "nama": MODEL[kunci], "accuracy_tabel5": acc_ref, "accuracy_baru": round(acc, 2),
                  "selisih_accuracy_pp": round(d_acc, 2), "f1w_tabel5": f1_ref, "f1w_baru": round(f1w, 2),
                  "selisih_f1w_pp": round(d_f1, 2), "toleransi_pp": TOL[grup],
                  "kesamaan_prediksi_dengan_asli_persen": round(float(sama), 2),
                  "kriteria": json.dumps(cek), "lulus": all(cek.values())})
hasil = pd.DataFrame(baris)
tulis_csv_atomik(hasil, DIR_KESETARAAN / "TABEL_KESETARAAN.csv")
keputusan = {"lulus_semua": bool(hasil["lulus"].all()), "per_model": hasil.set_index("model")["lulus"].to_dict(),
             "toleransi_pp": TOL, "perbandingan_vektor_w2v_ft": vek,
             "fine_tuning": {k: ft[k] for k in ("epoch_terpilih", "riwayat_validasi", "waktu_latih_menit", "gpu", "versi")}}
tulis_json_atomik(keputusan, DIR_KESETARAAN / "KEPUTUSAN_KESETARAAN.json")
log("\n" + hasil.drop(columns="kriteria").to_string(index=False))
log("LULUS SEMUA:", keputusan["lulus_semua"])
