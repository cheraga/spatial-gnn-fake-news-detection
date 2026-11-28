
# Experimental Notes

## Research Objective

This repository investigates spatial graph neural network
architectures for fake news detection using the UPFD Politifact
dataset.

The experiments focus on graph-level classification using
information represented by propagation graphs.

## Architectures

The repository documents two experimental directions:

1. Spatial Graph Convolutional Network (GCN).
2. Optimized GraphSAGE architecture.

The two architectures must be evaluated and reported separately.

## GCN Experiment

The original GCN experiment is retained as an exploratory
baseline.

Its test results are documented in the main README.

The test set was inspected during development, so these
results are not considered an unbiased independent estimate.

## GraphSAGE Experiment

The optimized GraphSAGE experiment was evaluated on the
validation set using five random seeds.

The best validation run achieved:

- Accuracy: 93.55%
- Precision: 90.00%
- Recall: 100.00%
- F1-score: 94.74%
- ROC-AUC: 93.16%
- PR-AUC: 92.44%

These values represent validation performance only.

## Limitations

The dataset contains 314 graphs, which limits the statistical
strength of conclusions.

The validation set contains 31 graphs. A change in the
classification of a single graph can noticeably affect the
reported metrics.

Selecting the best seed and threshold using the same small
validation set can lead to optimistic estimates.

The experiments do not establish state-of-the-art performance.

## Future Work

- Independent evaluation with a locked protocol.
- Group-aware data splitting where source identifiers exist.
- Repeated cross-validation.
- Comparison with additional graph neural network architectures.
- Ablation studies for pooling and regularization.
- Confidence intervals and statistical analysis.
- Evaluation on additional fake-news datasets.
