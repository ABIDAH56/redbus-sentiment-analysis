# Result tables

These files contain aggregate values only: no review text, review identifiers or reviewer information. They were prepared from the outputs of the original experiments, not from a new run of the copies in this repository.

| File | Article | Content |
|---|---|---|
| `results/confusion_matrices.csv` | Figures 6 to 8; basis of Tables 5 and 6 | Counts of test reviews by true and predicted label, nine models |
| `results/table5_model_performance.csv` | Table 5 | Accuracy and weighted precision, recall and F1 |
| `results/table6_per_class_metrics.csv` | Table 6 | Precision, recall and F1 per class |
| `results/table7_bootstrap_ci95.csv` | Table 7 | Accuracy and weighted F1 with bootstrap 95% confidence intervals |
| `results/table8_mcnemar_holm.csv` | Table 8 | Exact McNemar tests with Holm correction |
| `results/table9_dietterich_5x2cv.csv` | Table 9 | Dietterich 5x2cv paired t-test on accuracy |

## Units and rounding

- Tables 5, 6 and 7: percentages with two decimals. Tables 5 and 6 are computed from the confusion matrices.
- Table 8: discordant counts, and p-values without rounding. `p_holm_family` is the Holm value within the family of the pair (k = 4 or k = 3); `p_holm_k7` treats the seven pairs as one family.
- Table 9: `mean_difference_points` is model 1 minus model 2 in percentage points, averaged over ten runs; `t`, `df` and the p-values are not rounded. The statistic `t` uses the first-run difference, not the mean.
- The article shows Tables 8 and 9 with rounded values.

## Sources

Table 7 combines the intervals of six models with those of the three MultinomialNB models on Word2Vec, FastText and IndoBERT, whose predictions were regenerated from saved vectors. Tables 7 and 8 correspond to the scripts in `src/significance/`, and Table 9 to the scripts in `src/cv5x2/`.
