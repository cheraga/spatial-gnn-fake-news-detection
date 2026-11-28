
# Spatial Graph Neural Networks for Fake News Detection

**A research-oriented study of spatial graph neural networks for fake news detection using the UPFD Politifact dataset.**

This repository investigates graph-level fake news classification using spatial Graph Neural Network architectures, with experiments involving Graph Convolutional Networks (GCN) and GraphSAGE.

The project focuses on model development, experimental evaluation, validation analysis, reproducibility, and transparent reporting of research limitations.

---

## Table of Contents

- [Overview](#overview)
- [Research Objectives](#research-objectives)
- [Dataset](#dataset)
- [Experimental Data Splits](#experimental-data-splits)
- [Model Architectures](#model-architectures)
- [Experimental Configuration](#experimental-configuration)
- [Experimental Results](#experimental-results)
- [Evaluation Metrics](#evaluation-metrics)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Reproducibility](#reproducibility)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Dataset Reference](#dataset-reference)
- [Citation](#citation)
- [License](#license)
- [Author](#author)

---

## Overview

Fake news detection is an important research problem due to the rapid dissemination of misleading information through online social networks.

Traditional machine learning approaches frequently focus on textual content or user-level characteristics. Graph Neural Networks provide an alternative approach by learning representations from graph structures and relationships between entities.

This project explores spatial graph neural network architectures for fake news detection using propagation graph representations.

Two experimental directions are documented:

1. Spatial Graph Convolutional Network (GCN).
2. Optimized GraphSAGE architecture.

The experiments investigate graph-level classification performance using the UPFD Politifact dataset.

## Research Objectives

The main objectives are:

- Investigate spatial graph neural networks for fake news detection.
- Implement graph-level classification architectures.
- Study GCN and GraphSAGE experimental configurations.
- Analyze the influence of random initialization on model performance.
- Evaluate classification performance using multiple metrics.
- Examine validation performance and threshold selection.
- Document experimental procedures and limitations.
- Support transparent and reproducible research.

---

## Dataset

The experiments use the **UPFD Politifact dataset**.

### Dataset Statistics

| Property | Value |
|---|---:|
| Dataset | UPFD Politifact |
| Total graphs | 314 |
| Fake news graphs | 157 |
| Real news graphs | 157 |
| Node feature dimension | 310 |
| Classification task | Binary graph classification |
| Graph representation | News propagation graphs |

The dataset contains graph representations associated with fake and real news stories.

### Experimental Data Splits

The documented experimental split is:

| Split | Number of Graphs |
|---|---:|
| Training | 62 |
| Validation | 31 |
| Test | 221 |
| Total | 314 |

**Important evaluation note:**

The test set was inspected during multiple exploratory development stages. Therefore, it cannot be considered an untouched independent holdout set.

The original test results are retained for transparency and historical comparison. They should not be interpreted as an unbiased final estimate of generalization performance.

---

## Model Architectures

### 1. Spatial Graph Convolutional Network (GCN)

The original GCN experiment investigates spatial graph convolution for learning node representations from graph structure and node features.

The learned node representations are aggregated into graph-level representations for binary classification.

The documented architecture includes:

- Two graph convolution layers.
- Hidden dimension of 64.
- ReLU activation.
- Dropout regularization.
- Global mean pooling.
- Global max pooling.
- Graph-level classification head.

### 2. Optimized GraphSAGE

A second experimental configuration investigates GraphSAGE for graph-level fake news classification.

The architecture includes:

- Two GraphSAGE convolution layers.
- Hidden dimension of 64.
- Batch normalization.
- ReLU activation.
- Dropout of 0.35.
- Global mean pooling.
- Global max pooling.
- Multilayer perceptron classification head.

GraphSAGE experiments were conducted using five random seeds to investigate validation performance variability.

---

## Experimental Configuration

### GraphSAGE Training Configuration

| Parameter | Value |
|---|---:|
| Architecture | GraphSAGE |
| Convolution layers | 2 |
| Hidden dimension | 64 |
| Optimizer | AdamW |
| Learning rate | 0.0005 |
| Weight decay | 0.0001 |
| Maximum epochs | 100 |
| Early stopping patience | 15 |
| Batch size | 16 |
| Dropout | 0.35 |
| Gradient clipping | 2.0 |
| Loss function | Class-weighted binary cross-entropy |

### Random Seeds

The following random seeds were used:

- 7
- 21
- 42
- 123
- 2025

### Model Selection

The validation set was used for:

- Monitoring validation loss.
- Early stopping.
- Checkpoint selection.
- Classification threshold selection.

The test set was not used for selecting the best GraphSAGE validation checkpoint or threshold in this experiment.

---

## Experimental Results

Results are reported separately for each experimental configuration.

### 1. Original GCN Experiment

The original GCN experiment reported the following five-run test results:

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Accuracy | 62.62% | 14.20% |
| Precision | 60.77% | 12.24% |
| Recall | 94.16% | 9.29% |
| F1-score | 72.77% | 7.19% |
| ROC-AUC | 69.11% | 15.24% |
| PR-AUC | 67.87% | 15.43% |

The all-positive baseline achieved an F1-score of 67.67%.

These results are retained as historical exploratory results.

The original experiment showed relatively high recall but lower precision and considerable variability across runs.

Because the test set was inspected during exploratory development, these results should not be interpreted as an unbiased independent evaluation.

### 2. Optimized GraphSAGE Validation Results

The optimized GraphSAGE configuration was evaluated on the validation set.

The best validation run was obtained using random seed 2025.

| Metric | Validation Result |
|---|---:|
| Accuracy | 93.55% |
| Precision | 90.00% |
| Recall | 100.00% |
| F1-score | 94.74% |
| ROC-AUC | 93.16% |
| PR-AUC | 92.44% |
| Balanced Accuracy | 92.31% |
| Selected Threshold | 0.63 |

### Validation Confusion Matrix

| | Predicted Real (0) | Predicted Fake (1) |
|---|---:|---:|
| Actual Real (0) | 11 | 2 |
| Actual Fake (1) | 0 | 18 |

### Multi-Seed Validation Results

| Seed | Accuracy | F1-score | ROC-AUC | Threshold |
|---|---:|---:|---:|---:|
| 7 | 87.10% | 90.00% | 91.88% | 0.31 |
| 21 | 90.32% | 92.31% | 91.03% | 0.24 |
| 42 | 87.10% | 88.24% | 87.61% | 0.68 |
| 123 | 90.32% | 91.89% | 91.45% | 0.30 |
| 2025 | 93.55% | 94.74% | 93.16% | 0.63 |

**Interpretation:**

The GraphSAGE experiment achieved promising validation results across the five random seeds.

However, the validation set contains only 31 graphs. The metrics are therefore sensitive to individual predictions.

The best seed and classification threshold were selected using the validation set. Consequently, the best validation result should be interpreted as a model-selection result rather than an independent estimate of generalization.

These GraphSAGE metrics are validation results, not test results.

---

## Evaluation Metrics

The experiments consider multiple evaluation metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive samples detected |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Ranking performance across classification thresholds |
| PR-AUC | Precision-recall performance |
| Balanced Accuracy | Average recall across both classes |
| Confusion Matrix | Detailed classification error analysis |

Using multiple metrics provides a more complete view of model behavior than accuracy alone.

---

## Repository Structure

The repository is organized around source code, experiment configurations, results, and research documentation.

```text
spatial-gnn-fake-news-detection/
│
├── configs/
│   └── graphsage_experiment.yaml
│
├── docs/
│   ├── REPRODUCIBILITY.md
│   └── EXPERIMENTAL_NOTES.md
│
├── results/
│   ├── graphsage_validation_metrics.json
│   └── [existing experiment results]
│
├── src/
│   └── [source code]
│
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt
```

Only files actually committed to the repository should be considered available.

---

## Installation

### Requirements

The project uses Python and graph deep learning libraries.

Main dependencies include:

- Python
- PyTorch
- PyTorch Geometric
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- NetworkX

Install the dependencies listed in the repository:

```bash
pip install -r requirements.txt
```

PyTorch and PyTorch Geometric installation commands may depend on the operating system, Python version, hardware, and CUDA configuration.

For compatible installation instructions, refer to the official documentation:

- PyTorch: https://pytorch.org/
- PyTorch Geometric: https://pytorch-geometric.readthedocs.io/

---

## Running the Project

Clone the repository:

```bash
git clone https://github.com/cheraga/spatial-gnn-fake-news-detection.git
```

Enter the project directory:

```bash
cd spatial-gnn-fake-news-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Obtain the UPFD Politifact dataset from its original source and prepare the data according to the preprocessing procedure used in the experiments.

Execute the training and evaluation scripts available in the `src/` directory.

The exact execution commands depend on the scripts committed to the repository.

---

## Reproducibility

Reproducibility is an important consideration in this project.

The GraphSAGE validation experiments use five random seeds:

```text
7, 21, 42, 123, 2025
```

The validation set is used for model selection and classification threshold selection.

For future experiments, the following information should be preserved:

- Dataset version and preprocessing procedure.
- Original train, validation, and test indices.
- Model architecture.
- Training hyperparameters.
- Random seeds.
- Model checkpoints.
- Prediction probabilities.
- Classification thresholds.
- Evaluation metrics.
- Software and library versions.

Additional documentation should be maintained in:

- `docs/REPRODUCIBILITY.md`
- `docs/EXPERIMENTAL_NOTES.md`

---

## Limitations

Several limitations should be considered when interpreting the experimental results.

### Dataset Size

The UPFD Politifact dataset contains 314 graphs, limiting the statistical strength of conclusions.

### Validation Sample Size

The validation set contains 31 graphs. A single prediction can noticeably affect the reported metrics.

### Test Set Usage

The original test set was inspected during exploratory development. It is therefore not considered an untouched independent holdout set.

### Random Seed Variability

Performance varies across random seeds, highlighting the importance of reporting multiple runs rather than relying on a single favorable result.

### Model Selection

Selecting the best seed and classification threshold using the same small validation set can lead to optimistic validation estimates.

### Generalization

The reported validation results do not establish generalization to other datasets, platforms, or real-world fake news detection environments.

### Future Independent Evaluation

A stronger evaluation protocol should use a locked model configuration and a genuinely independent evaluation procedure.

Where source or event identifiers are available, group-aware splitting should be considered to reduce the risk of related graphs appearing across different partitions.

---

## Future Work

Potential research directions include:

- Independent test evaluation using a locked experimental protocol.
- Repeated cross-validation.
- Group-aware evaluation where appropriate identifiers are available.
- Comparison with additional spatial and temporal GNN architectures.
- Ablation studies for pooling strategies.
- Robustness analysis.
- Confidence intervals and statistical analysis.
- Evaluation on additional fake news datasets.
- Explainability methods for graph-level predictions.
- Computational efficiency and scalability analysis.

---

## Dataset Reference

The project uses the UPFD framework.

Please cite the original dataset research:

Dou, Y., Shu, K., Xia, C., Yu, P. S., & Sun, L. (2021).

**User Preference-aware Fake News Detection.**

Proceedings of the 44th International ACM SIGIR Conference on Research and Development in Information Retrieval.

Original project:

https://github.com/safe-graph/GNN-FakeNews

---

## Citation 

cff-version: 1.2.0
message: "If you use this software, please cite this repository."
title: "Spatial Graph Neural Networks for Fake News Detection on the UPFD Politifact Dataset"
type: software

authors:
  - family-names: "Cheraga"
    given-names: "Rafik"

date-released: 2026-11-28

repository-code: "https://github.com/cheraga/spatial-gnn-fake-news-detection"

abstract: >
  A research-oriented implementation and experimental study
  of spatial graph neural networks for fake news detection
  using the UPFD Politifact dataset. The repository documents
  GCN and GraphSAGE architectures, graph-level classification,
  validation experiments, and reproducibility considerations.

keywords:
  - Fake News Detection
  - Graph Neural Networks
  - GraphSAGE
  - Graph Convolutional Networks
  - Deep Learning
  - Graph Classification
  - UPFD
  - Machine Learning

license: MIT

---

## License

MIT License

Copyright (c) 2026 Rafik Cheraga

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


---

## Author

**Rafik Cheraga**

Master's Student in Networks and Telecommunications Engineering.

Research interests:

- Graph Neural Networks
- Fake News Detection
- Machine Learning
- Deep Learning
- Graph Representation Learning
- Network Intelligence

GitHub:

https://github.com/cheraga

---

## Acknowledgments

The author acknowledges the researchers behind the UPFD framework and the open-source graph learning ecosystem, including PyTorch and PyTorch Geometric.

Their research and software provide the foundation for the experiments documented in this repository.

---

## Research Transparency Statement

This repository distinguishes between exploratory test results and validation-based model-selection results.

The reported GraphSAGE metrics correspond to validation performance only.

The original GCN test results are retained for transparency, with their evaluation limitations explicitly documented.

No claim of state-of-the-art performance or independent test generalization is made based solely on the reported experiments.
