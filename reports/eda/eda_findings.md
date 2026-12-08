# EDA Findings

Data source: Backblaze Drive Stats (backblaze.com/drivestats). Model: TOSHIBA MG08ACA16TEY.

## Dataset overview
- Rows: 66,728, Drives: 821, Failed drives: 247
- Date range: 2025-07-01 00:00:00 to 2025-09-30 00:00:00
- SMART columns: 40

## Class imbalance
- Positive rate: 9.5177% (6,351 positive rows)
- Accuracy is meaningless here; a model predicting 'never fails' scores far above 99%.

## Heavy-tailed columns
- 7 columns flagged heavy-tailed (min >= 0, skew above threshold): smart_12_raw, smart_192_raw, smart_193_raw, smart_196_raw, smart_198_raw, smart_4_raw, smart_5_raw

## Highly correlated pairs
- 5 column pairs exceed the correlation threshold (0.95).

## Informative missingness
- 0 SMART columns have a null-rate difference > 0.2 between label_30d=1 and label_30d=0 rows: 

## Top associated features (by single-feature PR-AUC)
- smart_242_raw: PR-AUC=0.115, ROC-AUC=0.533
- smart_9_raw: PR-AUC=0.112, ROC-AUC=0.535
- smart_5_raw: PR-AUC=0.109, ROC-AUC=0.500
- smart_193_raw: PR-AUC=0.108, ROC-AUC=0.534
- smart_196_raw: PR-AUC=0.108, ROC-AUC=0.500
- smart_198_raw: PR-AUC=0.104, ROC-AUC=0.501
- smart_241_raw: PR-AUC=0.096, ROC-AUC=0.460
- smart_9_normalized: PR-AUC=0.096, ROC-AUC=0.468
- smart_8_raw: PR-AUC=0.095, ROC-AUC=0.500
- smart_8_normalized: PR-AUC=0.095, ROC-AUC=0.500

## Leakage flags
- None found by the automated scan. Still review manually before training.

## Location observations
- See reports/eda/by_datacenter.csv, by_vault_id.csv, by_pod_id.csv for positive-rate skew across location groups; reviewed further in the ablation step (FR-17).

## Decisions for cleaning and feature engineering
- Clip and log-transform heavy-tailed columns in TrainOnlyCleaner (skew_threshold=2.0).
- Drop one column from each highly correlated pair (threshold=0.95).
- Keep informative-missingness columns but add missing-value indicators at imputation time.
- Investigate every leakage-flagged column before including it in the feature table.
- Carry location columns into the ablation study (FR-17) rather than deciding here.