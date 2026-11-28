# Limitations

## Dataset Scale

The experiments use 314 graphs from the Politifact
subset of UPFD. This is a relatively small dataset
for drawing broad conclusions.

## Evaluation History

The test set was used repeatedly during earlier
exploratory stages. It cannot be considered an
untouched independent holdout set.

## Random-Seed Sensitivity

Performance varies considerably across the five runs.
This indicates sensitivity to random initialization
and training variability.

## Prediction Bias

Several runs show a tendency toward positive-class
predictions. The all-positive baseline demonstrates
why accuracy and F1-score must be interpreted alongside
prediction distributions and discrimination metrics.

## External Generalization

No independent external dataset is used to establish
generalization to other platforms or domains.

## Scope

The study is an exploratory reproducibility and
stability analysis. It does not claim state-of-the-art
performance.
