
# Reproducibility

## Dataset

This project uses the UPFD Politifact dataset.

Dataset statistics:

- Total graphs: 314
- Fake news graphs: 157
- Real news graphs: 157
- Node feature dimension: 310

The dataset is associated with the UPFD research framework.

## Data Splits

The experiments documented in this repository use:

| Split | Number of Graphs |
|---|---:|
| Training | 62 |
| Validation | 31 |
| Test | 221 |
| Total | 314 |

The original test set was used during exploratory development.
Consequently, it is not treated as an untouched independent
holdout set.

## Random Seeds

The GraphSAGE validation experiments use:

- 7
- 21
- 42
- 123
- 2025

## Model Selection

The validation set is used for:

- Monitoring validation loss.
- Early stopping.
- Selecting the model checkpoint.
- Selecting the classification threshold.

The test set must not be used for model selection or threshold tuning.

## Reported Metrics

The project reports:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Balanced accuracy
- Confusion matrix

## Reproducibility Limitations

Results may vary due to:

- Random initialization.
- Hardware and software versions.
- PyTorch and PyTorch Geometric versions.
- Data loading and preprocessing differences.
- Small dataset size.

The reported validation metrics should not be interpreted as
independent test performance.

## Future Evaluation

A future evaluation should use a locked model configuration
and a genuinely independent evaluation protocol.

Where source or event identifiers are available, group-aware
splitting should be considered to reduce the risk of related
graphs appearing across different partitions.
