# Reproducibility

This document states what is needed to run the code and what was checked on the copies in this repository. The study was not rerun in full from these copies.

## Environments

| Use | Environment |
|---|---|
| Original notebook runs | Google Colab (T4 GPU for IndoBERT). The saved output of `notebooks/03_tfidf_unigram.ipynb` records Python 3.13.16, pandas 2.2.3 and scikit-learn 1.6.1. |
| Original 5x2cv runs | Local machine with an RTX 4050 Laptop GPU and torch 2.11.0+cu130. |
| Original computation of Tables 7 and 8 | Python 3.13.2, numpy 2.2.6, scipy 1.15.3. |
| Checks of these copies, notebooks 02 and 03 | Python 3.13.2, pandas 2.2.3, scikit-learn 1.6.1. |
| Checks of these copies, notebooks 04 to 09 and all scripts that were run | Python 3.13.2, torch 2.11.0+cu130, transformers 5.22.0, gensim 4.4.0, scikit-learn 1.6.1, numpy 2.1.3, scipy 1.16.3. |

The saved outputs of notebooks 04, 05 and 09 record Python 3.13.18, and notebook 05 records numpy 2.4.6.

The pinned packages are in `requirements.txt`. That file was not installed into a clean environment as a test. A Jupyter environment is needed to open the notebooks and is not listed in it.

## Data folder

All inputs and outputs are kept in one data folder, which is not part of the repository. It is set by the environment variable `REDBUS_BASE_DIR`. The default is `data/` at the repository root; the notebooks reach it as `../data`, so run them with `notebooks/` as the working directory. If you set the variable, give it an absolute path.

```text
data/
  checkpoint_redbus_reviews.csv, dataset_redbus_reviews.csv, dataset_redbus_reviews.xlsx
  hasil_penelitian/
    07_dataset_split.csv          (and files 01_ to 06_, the lexicon)
    ngram/Unigram/
    semantik/{Word2Vec, FastText, IndoBERT}/
    indobert_finetune/
    rekap_perbandingan_lengkap/
    reproduksi_mnb/
    statistik/
    cv5x2/
    sensitivitas/
```

## Expected inputs

The checksums identify the files used for the article. A different file gives a warning or stops the run, depending on the notebook or script. For the six vector files, the checksums are those of the saved copies used to regenerate the MultinomialNB predictions; see Limits.

| File | MD5 |
|---|---|
| `dataset_redbus_reviews.csv` | `7a82f4d26ebc139d32407239b28b0d14` |
| `07_dataset_split.csv` | `81dbada792ef8c1485ced0748421f328` |
| `kamus_colloquial_indonesian_lexicon.csv` | `3b4ecbb14dadc8619ba3500794a26d96` |
| `Word2Vec_X_train.npy` | `e5847ffb5cb9a3b225ca211880da6be0` |
| `Word2Vec_X_test.npy` | `b3c6f84059b78bb2d1879875fc56926f` |
| `FastText_X_train.npy` | `8a1f9a93e7029a70411926df5e8aed46` |
| `FastText_X_test.npy` | `c18a3ed475f16e0b68d52795db8f0257` |
| `IndoBERT_X_train.npy` | `839cd1568297c1caea8375557592c7a1` |
| `IndoBERT_X_test.npy` | `58217969538ccd0813eb12c4bed204be` |
| 5x2cv fold index `indeks_fold_5x2.csv` | `a1716dd18ed54a54fb81df0259187747` |

## Run order

Notebooks:

1. `notebooks/01_scrape_reviews.ipynb`
2. `notebooks/02_preprocess_and_split.ipynb`
3. `notebooks/03_tfidf_unigram.ipynb`
4. `notebooks/04_word2vec.ipynb`
5. `notebooks/05_fasttext.ipynb`
6. `notebooks/06_indobert.ipynb`
7. `notebooks/07_multinomialnb_embeddings.ipynb`
8. `notebooks/08_embedding_diagnostics.ipynb`
9. `notebooks/09_duplicate_text_sensitivity.ipynb`

Several cells stop when their output files already exist, so use an empty results folder for a new run.

Significance scripts, from the repository root, after notebooks 03 to 07:

```bash
python -X utf8 src/significance/reproduce_mnb_predictions.py
python -X utf8 src/significance/mcnemar_bootstrap.py
python -X utf8 src/significance/bootstrap_ci_mnb.py
python -X utf8 src/significance/mcnemar_holm.py
```

5x2cv scripts, from the repository root, after the significance scripts:

```bash
python -X utf8 src/cv5x2/s02_buat_fold.py
python -X utf8 src/cv5x2/s03_ekstraksi_indobert_beku.py
python -X utf8 src/cv5x2/s05_finetune.py kesetaraan
python -X utf8 src/cv5x2/s04_kesetaraan_klasik.py
python -X utf8 src/cv5x2/s04b_keputusan_kesetaraan.py
python -X utf8 src/cv5x2/s05_finetune.py 5x2cv
python -X utf8 src/cv5x2/s06_5x2cv_klasik.py
python -X utf8 src/cv5x2/s07_verifikasi_rumus.py
python -X utf8 src/cv5x2/s08_analisis_statistik.py
python -X utf8 src/cv5x2/s11_diagnostik_ukuran_latih.py
```

`src/cv5x2/s08_analisis_statistik.py` compares its decisions with McNemar Holm p-values that are written in the script.

## Checks of the copies (2026-12-22)

A test runner, not Jupyter or Colab, executed the notebook code cells and skipped package installation lines. The checks used the original data and, where stated, saved files of the original runs. There are two records:

- The final check ran notebooks 03 to 09, the four significance scripts, `s02`, `s04`, `s04b`, `s06`, `s07` and `s08`, starting from the original split. It recorded 64 PASS, 1 PARTIAL and no failure. It did not repeat the setup step or notebook 02.
- An earlier check of the copies, which included the setup step and notebook 02, recorded 71 PASS and 1 PARTIAL.

The table lists both; the notebook 02 row comes from the earlier check.

| Part | Result |
|---|---|
| Notebook 02 (without the nltk download cell) | 12,189 rows, split 9,751/2,438, compared columns and file MD5 equal to the original split |
| Notebook 03 (without the word cloud cell) | 5,736 features, 23 empty test vectors, predictions identical to the original; MultinomialNB 87.00 / 84.90 and LinearSVC 87.24 / 85.84 (accuracy / weighted F1, %) |
| Notebooks 04 and 05 | vocabulary 1,266; zero test vectors 37 and 0; LinearSVC predictions identical; accuracy 84.66 and 84.17 |
| Notebook 06 (partly) | with saved IndoBERT vectors and saved fine-tuning predictions: LinearSVC 86.83 / 85.97, predictions identical; the result collection cell finished |
| Notebook 07 | the three confusion matrices equal the original ones; accuracy 83.02, 83.14 and 72.81 |
| Notebook 08 | 4,470 words (77.93%) below the minimum count, 1,972 test tokens (8.97%) without a Word2Vec vector, mean cosine 0.971 and 0.992 |
| Notebook 09 | 789 identical test reviews (32.36%); accuracy drop between 3.99 and 5.58 points |
| Significance scripts | all four ran; outputs equal the original files within 1e-9 |
| `s02` | fold file identical to the original |
| `s04`, `s04b` | all nine equivalence checks passed, using the saved IndoBERT feature cache and the saved fine-tuning marker file |
| `s06` | three representation groups of one fold were recomputed and their six prediction files match the originals; the other 37 groups were reused |
| `s07`, `s08` | formula checks matched; the Table 9 file equals the original within 1e-12, using saved predictions |

The PARTIAL item: `reproduce_mnb_predictions.py` warned that the four Word2Vec and FastText vector files have MD5 values different from the originals. These vectors were regenerated locally and differ from the original values by at most 5.9e-5. The predictions were identical.

Notebooks 03 to 05 and 07 to 09 ran on a CPU, and the scripts ran with cached IndoBERT vectors. The copies have not been tested on Colab.

In the final check, notebook 09 printed `SAMA` (same MD5 as the file used for the article) for the split and the fine-tuned prediction file, and `BERBEDA` (different) for the other four prediction files. Notebooks 04 and 05 write the LinearSVC prediction column only, so the Word2Vec and FastText files differ from the article's files. The TF-IDF and IndoBERT predictions matched the originals although their file MD5 differed; line endings are a possible cause that was not verified. The notebook does not stop on an MD5 difference.

Some lines, output blocks and images were removed from the saved notebook outputs. The values that remain were not edited.

Not run: notebook 01, IndoBERT feature extraction and fine-tuning, the word cloud cell of notebook 03, the nltk download cell of notebook 02, and `s03`, `s05` and `s11`. For these three scripts only syntax and imports were checked.

## Limits

- The raw and processed review data are not shared. Without them the later steps cannot be run on the article's data.
- A new collection with notebook 01 gives a different dataset.
- The colloquial Indonesian lexicon is downloaded from the `master` branch of its source repository, so it can change. Notebook 02 warns if the MD5 differs.
- The IndoBERT model revision used in Colab: not recorded. The local 5x2cv runs used revision `c2cd0b51ddce6580eb35263b39b0a1e5fb0a39e2`.
- The accelerate and joblib versions used in Colab were not recorded.
- An earlier local rerun of the fine-tuning gave an accuracy of 89.05%, against 89.01% in the article, with 97.13% of predictions equal.
- The origin of the saved embedding files used to regenerate the MultinomialNB predictions cannot be verified by MD5, because no checksum list of the original source files is available. The agreement is shown by identical confusion matrices.
- Saved notebook outputs come from the original Colab runs, with the removals described above.
- Several cells and scripts compare data sizes or results with the article's values and stop if they differ. Notebooks 03 to 08 check the split sizes or class counts, or both. Notebook 02 (last cell), notebook 06 (last cell), notebooks 07 and 09, `mcnemar_bootstrap.py`, `bootstrap_ci_mnb.py` and `mcnemar_holm.py` check results or input files. A new collection, or a fine-tuning run that does not give 89.01% accuracy, therefore stops there. To run these parts, use the original saved prediction files.
