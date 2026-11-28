# Experimental Protocol

## Objective

To investigate the reproducibility and stability of a
spatial GCN for fake news detection on UPFD Politifact.

## Experimental Runs

Five runs are conducted using different random seeds:

- 42
- 123
- 2025
- 7
- 21

## Reported Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

## Baseline

An all-positive prediction baseline is included to
highlight the importance of examining class imbalance
and prediction behavior.

## Reporting

All five experimental runs are retained.

The mean and standard deviation are reported across runs.

The test set has a history of repeated exploratory use.
Consequently, the results are not interpreted as an
independent confirmatory evaluation.
