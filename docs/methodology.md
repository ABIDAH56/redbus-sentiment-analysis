# Methodology

The section numbers below are those of the article's Method section. Each section names the notebook or script that implements it.

## 2.1 Data collection

Implemented in `notebooks/01_scrape_reviews.ipynb`.

Reviews of the redBus application (`in.redbus.android`) on Google Play were collected with `google-play-scraper`, with Indonesian as the language and Indonesia as the country, sorted from the newest. The collection on October 6, 2026 yielded 12,254 reviews with unique review IDs, written between February 13, 2015 and October 4, 2026. Reviews with the same text but different IDs were kept. The features used are the review ID, rating, review text and review date. The raw data are not included in this repository.

## 2.2 Sentiment labeling

Implemented in `notebooks/02_preprocess_and_split.ipynb`.

Labels follow the user rating: 1 and 2 are negative, 3 is neutral, and 4 and 5 are positive. The labels in the data files are `negatif`, `netral` and `positif`.

## 2.3 Text preprocessing

Implemented in `notebooks/02_preprocess_and_split.ipynb`.

1. Cleaning: URLs and user mentions are removed, every character other than the letters A to Z and whitespace is removed, and a letter repeated three or more times in a row is collapsed to one.
2. Case folding: the text is converted to lowercase.
3. Normalization: non-standard words are replaced using the colloquial Indonesian lexicon and 46 manually added entries, which take priority.
4. Tokenization: the text is split on whitespace and only tokens longer than one character are kept.
5. Stopword removal: the Sastrawi stopword list is used. The words `tidak`, `belum`, `tanpa`, `bukan`, `jangan`, `nggak`, `ok`, `oke`, `ada`, `bisa` and `dapat` are not treated as stopwords, and `nya` is added. The resulting list has 116 stopwords.
6. Stemming: words are reduced to their base forms with Sastrawi.

Reviews with empty text after preprocessing are removed. This removed 65 reviews and left 12,189: 3,576 negative, 602 neutral and 8,011 positive. All representations use the resulting column `teks_ml`.

## 2.4 Dataset splitting

Implemented in `notebooks/02_preprocess_and_split.ipynb`.

The data are split 80:20, stratified by label, with `random_state = 42`: 9,751 training reviews and 2,438 test reviews. For IndoBERT fine-tuning, 10% of the training data is set aside for validation (8,775 training and 976 validation reviews). The split is made at the review level, so identical text can occur in both parts.

## 2.5 Text representation

### 2.5.1 TF-IDF unigram

Implemented in `notebooks/03_tfidf_unigram.ipynb`.

`TfidfVectorizer` with `ngram_range=(1,1)` and otherwise default parameters, fitted on the training data only. It produces 5,736 features; 23 test reviews have an empty vector.

### 2.5.2 Word2Vec

Implemented in `notebooks/04_word2vec.ipynb`.

gensim Word2Vec, CBOW, trained on the training tokens with `vector_size=100`, `window=5`, `min_count=5`, `sg=0`, `epochs=5`, `workers=1` and `seed=42`. A review vector is the mean of the vectors of its in-vocabulary words, and a zero vector if it has none.

### 2.5.3 FastText

Implemented in `notebooks/05_fasttext.ipynb`.

gensim FastText with the same parameters as Word2Vec and character subwords of length 3 to 6, which are the gensim defaults. Words outside the vocabulary receive vectors built from their subwords.

The vocabulary and similarity diagnostics of these two representations (article Section 3.6) are in `notebooks/08_embedding_diagnostics.ipynb`.

### 2.5.4 IndoBERT feature extraction

Implemented in `notebooks/06_indobert.ipynb`.

The model `indobenchmark/indobert-base-p1` is used without updating its weights. The `[CLS]` vector of the final layer (768 dimensions) represents a review, with a maximum length of 128 tokens. The input is the same preprocessed text as for the other representations.

## 2.6 Classification

### 2.6.1 Multinomial Naive Bayes

Implemented in `notebooks/03_tfidf_unigram.ipynb` (TF-IDF) and `notebooks/07_multinomialnb_embeddings.ipynb` (Word2Vec, FastText, IndoBERT).

`MultinomialNB` with smoothing `alpha` equal to 1. For the three dense representations, `MinMaxScaler(clip=True)` is fitted on the training vectors and applied to both parts before classification.

### 2.6.2 LinearSVC

Implemented in notebooks 03 to 06.

`LinearSVC` with `C=1.0`, `max_iter=10000` and `random_state=42`, in the one-vs-rest scheme.

### 2.6.3 Fine-tuned IndoBERT (comparator)

Implemented in `notebooks/06_indobert.ipynb`; the version used in cross-validation is `src/cv5x2/finetune.py`.

A classification layer is added to `indobenchmark/indobert-base-p1` and the whole model is trained for 3 epochs with learning rate 2e-5, batch size 16, AdamW, weight decay 0.01 and a linear scheduler with 10% warmup. The checkpoint with the highest macro-averaged F1 on the validation data is selected, as the article states. Macro-F1 serves this selection only.

## 2.7 Evaluation

Implemented in notebooks 03 to 07; the aggregate results are in `results/`.

Accuracy, precision, recall and F1 are computed on the same test data for all models, with weighted averages and per-class values. The reported F1 is F1-weighted.

## 2.8 Statistical testing

Implemented in `src/significance/` and `src/cv5x2/`.

- **Exact McNemar test** (two-sided binomial test on the discordant reviews). Initial family: (a) MultinomialNB and LinearSVC with TF-IDF; (b) LinearSVC with TF-IDF and with Word2Vec; (c) IndoBERT with LinearSVC and fine-tuned IndoBERT; (d) fine-tuned IndoBERT and TF-IDF with LinearSVC. Additional family: MultinomialNB against LinearSVC with (e) Word2Vec, (f) FastText and (g) IndoBERT. Pairs (b), (d), (e), (f) and (g) are exploratory.
- **Holm correction** at 0.05, separately for the initial family (k = 4) and the additional family (k = 3), and for all seven pairs together (k = 7) as a sensitivity analysis.
- **Bootstrap 95% confidence intervals** for accuracy and weighted F1, percentile method, 1,000 samples, seed 42, with the same resampling indices for all models.
- **Predictions of MultinomialNB on the dense representations** were regenerated from the saved vectors by `src/significance/reproduce_mnb_predictions.py`, without retraining the embeddings.
- **Dietterich 5x2cv paired t-test** on accuracy for the same seven pairs, seed 42. In every run the vocabulary, embeddings, scaling and classifiers are fitted on the training half only. IndoBERT feature vectors are extracted once without labels, and fine-tuned IndoBERT is trained from the pre-trained weights in every run.

Two analyses support the discussion of the results: the exclusion of test reviews whose text also occurs in the training data (`notebooks/09_duplicate_text_sensitivity.ipynb`, six models), and a post hoc check of the effect of training-set size (`src/cv5x2/s11_diagnostik_ukuran_latih.py`).
