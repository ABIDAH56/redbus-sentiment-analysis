# Comparing Text Representations for Sentiment Classification of redBus App Reviews

This repository holds the code and aggregate results of a study on Indonesian Google Play reviews of the redBus application.

## Overview

The study assigns each review to one of three classes: negative, neutral or positive. It compares four text representations, each with two classifiers, on the same 80:20 data split. Fine-tuned IndoBERT is an additional comparator.

## Objectives

- Compare Multinomial Naive Bayes and LinearSVC on TF-IDF unigram, Word2Vec, FastText and IndoBERT features.
- Compare IndoBERT feature extraction with fine-tuned IndoBERT on the same test data.

## Methodology

The pipeline collects reviews, labels them by star rating, preprocesses the text, splits the data, builds each representation, trains the classifiers and tests the differences between models. [docs/methodology.md](docs/methodology.md) gives the details and names the notebook or script for each step.

## Dataset

After preprocessing the dataset has 12,189 reviews: 3,576 negative, 602 neutral and 8,011 positive. Ratings 1 and 2 are labelled negative, 3 neutral, and 4 and 5 positive. This repository does not contain the raw or processed review data.

## Data collection

`notebooks/01_scrape_reviews.ipynb` uses `google-play-scraper` to collect reviews of `in.redbus.android` in Indonesian, newest first. The collection on October 6, 2026 returned 12,254 reviews. A new run returns a different dataset that contains personal data of reviewers. Do not publish its output.

## Preprocessing

1. Cleaning: URLs, mentions, digits, punctuation, emojis and repeated characters.
2. Case folding.
3. Normalization with a colloquial Indonesian lexicon and 46 manual entries.
4. Tokenization, keeping tokens longer than one character.
5. Stopword removal with 116 stopwords. Negation words stay in the text.
6. Stemming with Sastrawi.

## Text representations

### TF-IDF

scikit-learn `TfidfVectorizer` with `ngram_range=(1,1)` and other parameters at their defaults, fitted on the training data.

### Word2Vec

gensim Word2Vec trained on the training data: `vector_size=100`, `window=5`, `min_count=5`, `sg=0`, `epochs=5`, `workers=1`, `seed=42`. A review vector is the mean of its word vectors.

### FastText

gensim FastText with the Word2Vec settings and subwords of 3 to 6 characters.

### IndoBERT

`indobenchmark/indobert-base-p1` with unchanged weights. The 768-dimensional `[CLS]` vector represents a review, with a maximum length of 128 tokens.

## Classification

| Classifier | Settings |
|---|---|
| `MultinomialNB` | `alpha=1.0`; `MinMaxScaler(clip=True)` for dense vectors |
| `LinearSVC` | `C=1.0`, `max_iter=10000`, `random_state=42` |
| Fine-tuned IndoBERT (comparator) | 3 epochs, learning rate 2e-5, batch size 16, AdamW, weight decay 0.01, linear schedule with 10% warmup |

## Experimental configuration

The split is 80:20, stratified by label, with `random_state=42`: 9,751 training and 2,438 test reviews. Fine-tuning holds out 10% of the training data for validation and selects the checkpoint by macro-F1 on that validation data. The study did no hyperparameter tuning.

## Metrics

The study reports accuracy, precision, recall and F1, with weighted averages and per-class values. The reported F1 is F1-weighted. Weighted recall equals accuracy.

## Statistical testing

- Exact McNemar test for seven model pairs, with Holm correction.
- Bootstrap 95% confidence intervals (1,000 samples, seed 42).
- Dietterich 5x2cv paired t-test on accuracy for the same seven pairs.

## Results

Test set of 2,438 reviews (article Table 5, values in %).

| Representation | Classifier | Accuracy | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|---|---|---|---|---|---|
| TF-IDF unigram | MultinomialNB | 87.00 | 83.01 | 87.00 | 84.90 |
| Word2Vec | MultinomialNB | 83.02 | 79.48 | 83.02 | 81.12 |
| FastText | MultinomialNB | 83.14 | 79.16 | 83.14 | 81.09 |
| IndoBERT | MultinomialNB | 72.81 | 75.99 | 72.81 | 72.62 |
| TF-IDF unigram | LinearSVC | 87.24 | 85.09 | 87.24 | 85.84 |
| Word2Vec | LinearSVC | 84.66 | 80.83 | 84.66 | 82.66 |
| FastText | LinearSVC | 84.17 | 80.23 | 84.17 | 82.13 |
| IndoBERT | LinearSVC | 86.83 | 85.33 | 86.83 | 85.97 |
| IndoBERT | Fine-tuning | 89.01 | 87.55 | 89.01 | 88.15 |

These results come from one data split, and 32.36% of the test reviews have preprocessed text that also occurs in the training data. [results/README.md](results/README.md) describes the other result tables.

## Repository structure

```text
notebooks/          nine notebooks, from data collection to sensitivity analysis
src/paths.py        shared data locations
src/significance/   McNemar tests, bootstrap intervals, MultinomialNB predictions
src/cv5x2/          5x2 cross-validation experiment
results/            aggregate result tables
docs/               methodology, reproducibility, data and code availability
requirements.txt    pinned package versions
CITATION.cff        citation metadata for the code
```

## Installation

Run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

You also need a Jupyter environment for the notebooks. The experiments that used torch ran a CUDA build; see the comments in `requirements.txt`.

The code reads and writes data in `data/` at the repository root. To use another folder, set the environment variable `REDBUS_BASE_DIR` to its absolute path.

## Running the notebooks

Run the notebooks in order, with `notebooks/` as the working directory.

| Order | Notebook | Purpose |
|---|---|---|
| 1 | `notebooks/01_scrape_reviews.ipynb` | Collect reviews |
| 2 | `notebooks/02_preprocess_and_split.ipynb` | Label, preprocess, split |
| 3 | `notebooks/03_tfidf_unigram.ipynb` | TF-IDF unigram |
| 4 | `notebooks/04_word2vec.ipynb` | Word2Vec |
| 5 | `notebooks/05_fasttext.ipynb` | FastText |
| 6 | `notebooks/06_indobert.ipynb` | IndoBERT features and fine-tuning |
| 7 | `notebooks/07_multinomialnb_embeddings.ipynb` | MultinomialNB on dense vectors |
| 8 | `notebooks/08_embedding_diagnostics.ipynb` | Embedding diagnostics |
| 9 | `notebooks/09_duplicate_text_sensitivity.ipynb` | Identical-text sensitivity analysis |

## Running the statistical scripts

Some cells and scripts stop if their data or results differ from the article; see Limits in [docs/reproducibility.md](docs/reproducibility.md).

After notebooks 03 to 07, from the repository root:

```bash
python -X utf8 src/significance/reproduce_mnb_predictions.py
python -X utf8 src/significance/mcnemar_bootstrap.py
python -X utf8 src/significance/bootstrap_ci_mnb.py
python -X utf8 src/significance/mcnemar_holm.py
```

Then the 5x2cv experiment:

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

The scripts import `src/cv5x2/finetune.py`, `src/cv5x2/statistik.py` and `src/cv5x2/umum.py` as modules.

## Google Colab

The original notebooks ran on Google Colab. The copies in this repository have not been tested on Colab.

1. Upload a notebook to Google Colab, or open it there.
2. To keep files between sessions, set `USE_GOOGLE_DRIVE = True` in the configuration cell. The data folder is then a folder named `redbus-sentiment-analysis` in your Google Drive.
3. Select a GPU runtime for notebook 06.

The evidence for CPU and GPU use is as follows. The checks of these copies ran notebooks 03 to 05 and 07 to 09 on a CPU, and ran the scripts with cached IndoBERT vectors. IndoBERT feature extraction and fine-tuning ran on a GPU in the original experiments and were not repeated.

## Reproducibility

The study was not rerun in full from these copies. The final check used the original data, the original split and saved files of the original runs for the IndoBERT steps and most of the cross-validation. It recorded 64 PASS, 1 PARTIAL and no failure, and did not repeat the setup step or notebook 02. An earlier check that included both recorded 71 PASS and 1 PARTIAL. The PARTIAL item is a checksum warning for locally regenerated Word2Vec and FastText vectors, which differ from the originals by at most 5.9e-5; the predictions were identical. See [docs/reproducibility.md](docs/reproducibility.md).

## Messages in the code

Printed messages and many names in the code are in Indonesian.

| Term | Meaning |
|---|---|
| `negatif`, `netral`, `positif` | negative, neutral, positive |
| `latih` | training |
| `uji` | test |
| `teks_ml` | preprocessed text used by the models |
| `ulasan` | review |
| `tersimpan` | saved |
| `jumlah` | count |

`Eksperimen_Word2Vec` and `Eksperimen_FastText` are the original names of notebooks 04 and 05.

## Data availability

"The review dataset used in this study was collected from the Google Play Store. The raw review data are not redistributed with this repository. The processed data are also not publicly provided. Information about the data collection and preprocessing procedures is documented in this repository."

## Code availability

"The source code and experimental scripts supporting this study will be made available in the associated repository at https://github.com/ABIDAH56/redbus-sentiment-analysis."

[docs/data-availability.md](docs/data-availability.md) also gives the wording to use after publication.

## Maintainer

Abidah Syujana Putra, Department of Informatics Engineering, Faculty of Intelligent Technology, Universitas Dian Nuswantoro, Semarang, Indonesia.

## Citation

`CITATION.cff` cites this code repository only. The associated journal article defines its own authorship, and the article is not yet published.

## License

MIT is planned and pending approval. There is no license file yet, so no reuse rights are granted.
