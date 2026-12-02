# Fairness audit of binary classifiers on clinical and admissions data

Do classifiers make equally good predictions for different groups of people, and is any bias a property of the model, the data, or both? We trained logistic regression (LR), k-nearest neighbors (KNN) and random forest (RF) on two very different datasets and audited each one for sex, age and race disparities.

**Zoe Leroux and Owen Fiedorowicz** · CS:3980 Ethics in Artificial Intelligence, University of Iowa (Spring 2026) · Full write-up: [`report.pdf`](report.pdf)

| | Heart failure mortality | Bar passage |
| --- | --- | --- |
| Records | 299 patients | 22,387 law graduates |
| Outcome | Death during follow-up (32% died) | Passed the bar (~94% passed) |
| Sensitive attributes | Sex, age | Sex, race |
| Best model | RF: recall 1.00, AUC 0.78 (threshold tuned for recall) | LR: AUC 0.79 |

## Key findings

- **Fairness depends on the dataset, not just the model.** All three models showed age disparities on the heart failure data (disparate impact ratios 0.54–0.75, below the 0.80 four-fifths rule). On the bar passage data, LR and RF showed racial disparities.
- **KNN was biased by sex on the small clinical dataset** (disparate impact ratio 0.63), likely because its distance-based predictions amplify unequal subgroup sizes.
- **Of six mitigation strategies tested, removing the sex feature worked best.** It cut KNN's true-positive-rate gap from 0.18 to 0.04 while keeping the highest recall of any strategy that passed. Fairlearn's Exponentiated Gradient made the gap worse (0.27) on this small, imbalanced dataset.

## Methods (heart failure notebook)

- Dropped the follow-up `time` variable because it leaks the outcome (patients who died had shorter follow-up; r = −0.53).
- 80/20 stratified train/test split; SMOTE for KNN; class weights for LR and RF; KNN k = 24 chosen by the elbow method.
- Decision thresholds tuned for recall (LR 0.30, KNN 0.35, RF 0.10), since missing a death costs more than a false alarm.
- Fairness metrics: demographic parity difference, equal opportunity difference, equalized odds difference and disparate impact ratio, by sex, age group and sex × age.
- Mitigation: subgroup-aware SMOTE, sample reweighting, dropping the sex feature, Exponentiated Gradient, group-specific thresholds and ThresholdOptimizer.

## Files

| File | Contents |
| --- | --- |
| `heart_failure_fairness_audit.ipynb` | Heart failure analysis: exploration, modeling, threshold tuning, fairness metrics and mitigation (Zoe Leroux) |
| `heart_failure_clinical_records_dataset.csv` | Heart failure data (299 patients, 13 columns) |
| `bar_pass_prediction.csv` | LSAC bar passage data (22,407 law graduates; the analysis uses `sex`, `race`, `lsat`, `ugpa` and the outcome `pass_bar`) |
| `report.pdf` | Final report covering both datasets |

The bar passage analysis was done by Owen Fiedorowicz and is summarized in the report.

## Running the notebook

The dataset (`heart_failure_clinical_records_dataset.csv`, from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records), CC BY 4.0) is included.

1. `python3 -m pip install -r requirements.txt`
2. `jupyter notebook heart_failure_fairness_audit.ipynb`, or open it in Google Colab and upload the CSV.

## Data sources

- Heart failure: Chicco & Jurman (2020), *BMC Medical Informatics and Decision Making* 20:16; original data from Ahmad et al. (2017), *PLOS ONE* 12(7): e0181001.
- Bar passage: Wightman (1998), LSAC National Longitudinal Bar Passage Study.

## Note on the report

The report is posted as submitted. One sentence in its abstract overstates the bar passage results: the tables and discussion show that LR and RF (not all three models) failed on race, and that all three models passed on sex.
