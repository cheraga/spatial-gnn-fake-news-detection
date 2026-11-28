Spatial Graph Neural Networks for Fake News Detection

A Reproducibility and Stability Study on the UPFD Politifact Dataset

""License: MIT" (https://img.shields.io/badge/License-MIT-yellow.svg)" (LICENSE)
""Python" (https://img.shields.io/badge/Python-3.x-blue.svg)"
""Research" (https://img.shields.io/badge/Type-Research%20Study-purple.svg)"
""Dataset" (https://img.shields.io/badge/Dataset-UPFD%20Politifact-orange.svg)"

---

Overview

This repository presents an experimental investigation of Spatial Graph Convolutional Networks (GCNs) for fake news detection using the UPFD Politifact dataset.

The primary objective is to investigate model performance, experimental stability across random seeds, and the reproducibility of graph-based fake news detection under a fixed experimental protocol.

Rather than claiming a new state-of-the-art architecture, this work emphasizes transparent experimental reporting, evaluation limitations, and reproducibility.

Research Objectives

The study focuses on:

- Evaluating a spatial graph neural network for fake news classification.
- Investigating performance variability across multiple random seeds.
- Examining the relationship between precision, recall, and F1-score.
- Documenting dataset construction and experimental splits.
- Reporting limitations that may affect the interpretation of test-set performance.
- Supporting independent verification and reproducibility.

Dataset

The experiments use the UPFD Politifact dataset.

Property| Value
Dataset| UPFD Politifact
Total graphs| 314
Training graphs| 62
Validation graphs| 31
Test graphs| 221
Task| Binary classification
Input representation| Graph-structured data

The reported experimental split is:

- Training: 62 graphs
- Validation: 31 graphs
- Testing: 221 graphs

The split and graph identity mapping should be examined alongside the experiment configuration and accompanying documentation.

Dataset note: The dataset is not redistributed in this repository unless explicitly permitted by its original license. Users should obtain it from the original source and comply with its terms of use.

Model and Experimental Protocol

The project investigates a Spatial Graph Convolutional Network (GCN).

The experimental protocol includes:

1. Graph-based feature representation.
2. Spatial graph convolution.
3. Binary classification.
4. Validation-based model selection.
5. Evaluation using multiple random seeds.
6. Reporting of classification and ranking metrics.

The reported experiments use five random seeds:

"42, 123, 2025, 7, 21"

The model-selection procedure uses validation performance rather than selecting the model based on the final test results.

Experimental Results

The following values represent the reported aggregate results across five random seeds.

Metric| Mean
Accuracy| 62.62%
Precision| 60.77%
Recall| 94.16%
F1-score| 72.77%
ROC-AUC| 69.11%
PR-AUC| 67.87%

Interpretation

The results indicate high recall, suggesting that the model identifies a substantial proportion of positive instances.

However, the relatively lower precision indicates that false-positive predictions remain an important limitation.

The ROC-AUC and PR-AUC results suggest moderate discrimination performance rather than strong evidence of generalization superiority.

These findings should be interpreted in the context of dataset size, class distribution, experimental variability, and evaluation limitations.

Important: These aggregate values are reported experimental observations, not guarantees of performance on independent datasets.

Reproducibility and Stability

Five random seeds were used to investigate sensitivity to stochastic initialization and training variability.

The repository documents the experimental setup and reported results to support independent inspection.

A complete reproduction should preserve:

- Dataset version and graph identity.
- Training, validation, and test assignments.
- Feature preprocessing.
- Model architecture.
- Training hyperparameters.
- Random seed configuration.
- Model-selection procedure.
- Evaluation metrics.

Reproduction results should be compared with the reported values rather than assumed to be identical.

Evaluation Limitations and Research Transparency

An important limitation concerns the historical use of the test set during exploratory experimentation.

Although the final reported protocol distinguishes training, validation, and test partitions, previous repeated inspection of test results may introduce selection bias.

Consequently:

- The reported test performance should not be interpreted as an unbiased estimate from a completely untouched test set.
- The results do not establish state-of-the-art performance.
- Performance on additional independent datasets remains to be investigated.
- Further external validation is necessary before making broad generalization claims.

This limitation is explicitly disclosed to support transparent scientific interpretation.

Repository Structure

spatial-gnn-fake-news-detection/
│
├── src/
│   └── Source code
│
├── configs/
│   └── Experimental configurations
│
├── docs/
│   └── Research documentation
│
├── results/
│   └── Experimental results
│
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md

The structure above describes the intended organization. Refer to the actual repository contents for the currently available files.

Installation

Clone the repository:

git clone https://github.com/cheraga/spatial-gnn-fake-news-detection.git

cd spatial-gnn-fake-news-detection

Create a virtual environment:

python -m venv .venv

Activate it.

Linux/macOS:

source .venv/bin/activate

Windows:

.venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

The dependency versions should be compatible with the PyTorch and PyTorch Geometric versions used by the implementation.

Running the Experiments

The source code and experiment configuration files are provided in the repository.

Before running the experiments:

1. Obtain the original UPFD Politifact dataset.
2. Verify the dataset paths and preprocessing configuration.
3. Check the installed dependency versions.
4. Verify the experimental split.
5. Use the documented random seed configuration.

Consult the source files and configuration files for the actual execution commands and implementation details.

Research Scope

This project is an experimental study of spatial graph neural networks for fake news detection.

Its contribution is centered on:

- Experimental evaluation.
- Multi-seed stability analysis.
- Reproducibility documentation.
- Transparent discussion of evaluation limitations.

It does not claim a new graph neural network architecture or state-of-the-art performance.

Citation

If you use this repository in academic work, please cite the software using the metadata provided in "CITATION.cff".

A permanent citation should be added once a citable research release or archival record becomes available.

License

This project is distributed under the MIT License.

See the "LICENSE" (LICENSE) file for details.

Copyright (c) 2026 Rafik Cheraga.

Author

Rafik Cheraga

Master's Student in Networks and Telecommunications Engineering

Research interests:

- Graph Neural Networks
- Fake News Detection
- Machine Learning
- Network Security
- Artificial Intelligence

GitHub: https://github.com/cheraga

---

Research Transparency Statement

The objective of this repository is to provide a transparent experimental record that can be inspected, reproduced, and critically evaluated by other researchers.

All reported findings should be interpreted within the documented experimental conditions and limitations.
