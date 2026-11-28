# Spatial Graph Neural Networks for Fake News Detection

## Overview

This repository accompanies a reproducibility and stability
study of a spatial Graph Convolutional Network (GCN) on the
Politifact subset of the UPFD dataset.

The study evaluates how model performance changes across
different random seeds and examines prediction behavior,
class-sensitive metrics, and experimental limitations.

## Dataset

- Dataset: UPFD
- Subset: Politifact
- Number of news graphs: 314
- Node feature dimension: 310
- Training graphs: 62
- Validation graphs: 31
- Test graphs: 221

The dataset is not redistributed in this repository.
Users should obtain it through the official UPFD source
and comply with its terms of use.

## Model

The spatial GCN consists of:

- Two graph convolutional layers.
- Hidden dimension: 64.
- Graph-level mean pooling.
- Graph-level max pooling.
- Dropout: 0.4.
- Binary classification output.

## Experimental Configuration

- Optimizer: Adam
- Learning rate: 0.001
- Weight decay: 0.0001
- Maximum epochs: 100
- Early stopping patience: 15
- Random seeds: 42, 123, 2025, 7, 21
- Checkpoint selection: validation loss
- Classification threshold: selected using validation data

## Results

Mean test performance across five runs:

| Metric | Mean | Standard deviation |
|---|---:|---:|
| Accuracy | 0.6262 | 0.1420 |
| Precision | 0.6077 | 0.1224 |
| Recall | 0.9416 | 0.0929 |
| F1-score | 0.7277 | 0.0719 |
| ROC-AUC | 0.6911 | 0.1524 |
| PR-AUC | 0.6787 | 0.1543 |

An all-positive baseline obtains an F1-score of 0.6767.
This comparison highlights the importance of examining
prediction behavior and class-sensitive metrics.

## Important Evaluation Note

The test set was used repeatedly during earlier exploratory
stages of the project. Therefore, it must not be described
as an untouched independent holdout set.

The reported results are presented as an exploratory
reproducibility and stability analysis, not as evidence
of state-of-the-art performance.

## Repository Structure

- `src/`: model and experiment code.
- `configs/`: experiment configuration.
- `results/`: original exported experiment results.
- `checkpoints/`: frozen model checkpoint.
- `notebooks/`: experiment notebook.
- `docs/`: methodology, protocol, and limitations.

## Reproducibility

The original frozen experiment exports should be used when
checking the reported results.

Any reconstructed implementation must be clearly identified
as a reconstruction unless it has been verified against
the original experiment code and outputs.

## License
MIT License

Copyright (c) 2026 Rafik Cheraga

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Citation

cff-version: 1.2.0
message: "If you use this software, please cite it."
title: "Spatial Graph Neural Networks for Fake News Detection"
authors:
  - family-names: Cheraga
    given-names: Rafik
license: MIT
type: software
