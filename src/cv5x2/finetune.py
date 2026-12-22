"""Fine-tune IndoBERT with the original configuration (as in notebooks/06_indobert.ipynb), for one train/test pair.

Inputs: the train and test data of one pair, passed in by the calling script (model indobenchmark/indobert-base-p1, max length 128, seed 42).
Outputs (per output folder): prediksi.csv, logit_uji.csv, riwayat_validasi.csv, review_id_validasi.csv, log_history.json.
Run command: none; imported by s05_finetune.py.
Adapted from the original analysis script: only paths and internal-file checks changed;
comments were translated to English.
"""
import json
import shutil
import time

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

from umum import ID2LABEL, LABEL2ID, md5_file, simpan_prediksi, tulis_csv_atomik

MODEL, MAX_LEN, SEED = "indobenchmark/indobert-base-p1", 128, 42
_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        _tok = AutoTokenizer.from_pretrained(MODEL)
    return _tok


class DS(torch.utils.data.Dataset):
    def __init__(self, d):
        self.enc = tokenizer()(d["teks_ml"].tolist(), truncation=True, max_length=MAX_LEN)
        self.y = d["label"].map(LABEL2ID).tolist()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.y[i]
        return item


def metrik_validasi(ev):
    p = ev.predictions.argmax(-1)
    return {"accuracy": accuracy_score(ev.label_ids, p),
            "f1_macro": precision_recall_fscore_support(ev.label_ids, p, average="macro", zero_division=0)[2]}


def jalankan(tr_all, te, out_dir, log):
    """tr_all: fold training data (file order); te: fold test data. Results are written to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoint_sementara"
    set_seed(SEED)
    tr_all = tr_all.reset_index(drop=True)
    te = te.reset_index(drop=True)
    tr, va = train_test_split(tr_all, test_size=0.10, stratify=tr_all["label"], random_state=SEED)
    # leakage control: validation data comes from the fold training data and does not overlap the test data
    assert set(va["review_id"]) <= set(tr_all["review_id"])
    assert not (set(va["review_id"]) | set(tr["review_id"])) & set(te["review_id"])
    log(f"Latih internal {len(tr)} | Validasi {len(va)} | Uji {len(te)}")

    model = AutoModelForSequenceClassification.from_pretrained(MODEL, id2label=ID2LABEL, label2id=LABEL2ID)
    assert model.classifier.out_features == 3
    warmup = int(0.1 * 3 * np.ceil(len(tr) / 16))
    args = TrainingArguments(
        output_dir=str(ckpt_dir), num_train_epochs=3, learning_rate=2e-5,
        per_device_train_batch_size=16, per_device_eval_batch_size=64,
        warmup_steps=warmup, weight_decay=0.01, lr_scheduler_type="linear",
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1_macro", greater_is_better=True,
        fp16=torch.cuda.is_available(), seed=SEED, report_to="none", logging_steps=50)
    trainer = Trainer(model=model, args=args, train_dataset=DS(tr), eval_dataset=DS(va),
                      data_collator=DataCollatorWithPadding(tokenizer()), compute_metrics=metrik_validasi)
    t0 = time.time()
    trainer.train()
    waktu = time.time() - t0
    riwayat = pd.DataFrame([r for r in trainer.state.log_history if "eval_f1_macro" in r])
    terbaik = trainer.state.best_model_checkpoint
    epoch_terbaik = float(riwayat.loc[riwayat["eval_f1_macro"].idxmax(), "epoch"])
    log(riwayat[["epoch", "eval_loss", "eval_accuracy", "eval_f1_macro"]].to_string(index=False))
    log(f"Checkpoint terpilih (F1-macro validasi): {terbaik} | epoch {epoch_terbaik} | {waktu / 60:.1f} menit")

    # evaluate once on the fold test data
    keluaran = trainer.predict(DS(te))
    logits = keluaran.predictions
    yp = np.array([ID2LABEL[i] for i in logits.argmax(-1)])
    simpan_prediksi(out_dir / "prediksi.csv", te["review_id"], te["label"].values, yp)
    tulis_csv_atomik(pd.DataFrame(logits, columns=[f"logit_{ID2LABEL[i]}" for i in range(3)])
                     .assign(review_id=te["review_id"].values), out_dir / "logit_uji.csv")
    tulis_csv_atomik(riwayat, out_dir / "riwayat_validasi.csv")
    tulis_csv_atomik(pd.DataFrame({"review_id": va["review_id"].values}), out_dir / "review_id_validasi.csv")
    with open(out_dir / "log_history.json", "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=1)
    info = {"n_latih_internal": len(tr), "n_validasi": len(va), "n_uji": len(te), "warmup_steps": warmup,
            "langkah_total": int(trainer.state.global_step), "checkpoint_terpilih": str(terbaik),
            "epoch_terpilih": epoch_terbaik, "pemilihan": "F1-macro validasi tertinggi (load_best_model_at_end)",
            "riwayat_validasi": riwayat[["epoch", "eval_loss", "eval_accuracy", "eval_f1_macro"]].to_dict("records"),
            "waktu_latih_menit": waktu / 60, "fp16": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "versi": {"torch": torch.__version__, "transformers": transformers.__version__,
                      "scikit-learn": sklearn.__version__},
            "md5_prediksi": md5_file(out_dir / "prediksi.csv"),
            "md5_review_id_validasi": md5_file(out_dir / "review_id_validasi.csv")}
    del trainer, model
    torch.cuda.empty_cache()
    shutil.rmtree(ckpt_dir, ignore_errors=True)            # checkpoint weights are deleted after the predictions are saved
    return yp, info
