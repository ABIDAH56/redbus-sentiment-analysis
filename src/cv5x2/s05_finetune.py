"""Fine-tune IndoBERT in two modes: 'kesetaraan' (original 80:20 split) or '5x2cv' (10 folds, resumable).

Inputs: the split dataset (paths.SPLIT), the fold index (umum.FOLD_PATH), and the earlier fine-tuning predictions (paths.PRED).
Outputs: under paths.CV_DIR: 04_UJI_KESETARAAN/finetune (kesetaraan), and 05_PREDIKSI_5X2CV and 09_CHECKPOINT_INDOBERT (5x2cv).
Run: python -X utf8 s05_finetune.py kesetaraan   or   python -X utf8 s05_finetune.py 5x2cv (GPU recommended).
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import PRED  # noqa: E402
from umum import (DIR_CKPT, DIR_KESETARAAN, DIR_PRED, N_REP, Log, indeks_fold, md5_file, metrik,  # noqa: E402
                  muat_data, muat_fold, tulis_json_atomik)


def kesetaraan():
    import finetune
    log = Log("s05_finetune_kesetaraan")
    out = DIR_KESETARAAN / "finetune"
    penanda = out / "SELESAI.json"
    if penanda.exists():
        log("Uji kesetaraan fine-tuning sudah selesai; tidak diulang."); return
    shutil.rmtree(out, ignore_errors=True)
    df = muat_data()
    tr = df[df["split"] == "train"]
    te = df[df["split"] == "test"]
    yp, info = finetune.jalankan(tr, te, out, log)
    m = metrik(te["label"].values, yp)
    lama = pd.read_csv(PRED["FT_prediksi.csv"], encoding="utf-8-sig")
    assert (lama["review_id"].values == te["review_id"].values).all()
    info.update({"metrik_uji": m, "kesamaan_prediksi_dengan_asli_persen": float((lama["pred_FineTuning"].values == yp).mean() * 100),
                 "metrik_asli_dari_prediksi": metrik(te["label"].values, lama["pred_FineTuning"].values)})
    tulis_json_atomik(info, penanda)
    log(json.dumps(info, indent=1, default=str))


def lima_kali_dua():
    import finetune
    log = Log("s05_finetune_5x2cv")
    gerbang = DIR_KESETARAAN / "KEPUTUSAN_KESETARAAN.json"
    if not gerbang.exists() or not json.loads(gerbang.read_text(encoding="utf-8"))["lulus_semua"]:
        raise RuntimeError("Uji kesetaraan belum lulus; 5x2cv tidak dijalankan.")
    df = muat_data()
    fd = muat_fold(df)
    for r in range(1, N_REP + 1):
        for j in (1, 2):
            run = f"r{r}_f{j}"
            out = DIR_CKPT / run
            penanda = DIR_PRED / run / "ib_ft.json"
            if penanda.exists():
                inf = json.loads(penanda.read_text(encoding="utf-8"))
                if md5_file(DIR_PRED / run / "ib_ft.csv") == inf["md5_prediksi"]:
                    log(f"{run}: sudah selesai dan tervalidasi, dilewati."); continue
                raise RuntimeError(f"{run}: MD5 prediksi tidak cocok dengan penanda")
            if out.exists():
                log(f"{run}: folder run tidak lengkap ditemukan, dihapus dan run diulang dari awal.")
                shutil.rmtree(out)
            latih, uji = indeks_fold(fd, r, j)
            log(f"===== {run}: latih {len(latih)} | uji {len(uji)} =====")
            yp, info = finetune.jalankan(df.iloc[latih], df.iloc[uji], out, log)
            (DIR_PRED / run).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out / "prediksi.csv", DIR_PRED / run / "ib_ft.csv")
            m = metrik(df["label"].values[uji], yp)
            info.update({"replikasi": r, "fold": j, "model": "ib_ft", "n_latih_fold": len(latih), "metrik_uji": m,
                         "md5_prediksi": md5_file(DIR_PRED / run / "ib_ft.csv")})
            tulis_json_atomik(info, penanda)
            log(f"{run}: accuracy {m['accuracy'] * 100:.2f}% | F1-weighted {m['f1_weighted'] * 100:.2f}% | "
                f"prediksi netral {m['prediksi_netral']}")


if __name__ == "__main__":
    {"kesetaraan": kesetaraan, "5x2cv": lima_kali_dua}[sys.argv[1]]()
