Spatial Graph Neural Networks for Fake News Detection

A Reproducibility and Stability Study on the UPFD Politifact Dataset

<p align="center">
  <img src="https://img.shields.io/badge/Research-Graph%20Machine%20Learning-7057ff?style=for-the-badge" alt="Research"/>
  <img src="https://img.shields.io/badge/Dataset-UPFD%20Politifact-blue?style=for-the-badge" alt="Dataset"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="MIT License"/>
</p><p align="center">
  <strong>Experimental Evaluation · Multi-Seed Stability · Reproducibility · Scientific Transparency</strong>
</p>---

Table of Contents

- "Abstract" (#abstract)
- "Research Objectives" (#research-objectives)
- "Dataset" (#dataset)
- "Methodology" (#methodology)
- "Experimental Configuration" (#experimental-configuration)
- "Results" (#results)
- "Scientific Interpretation" (#scientific-interpretation)
- "Reproducibility" (#reproducibility)
- "Limitations" (#limitations)
- "Repository Structure" (#repository-structure)
- "Installation" (#installation)
- "Execution" (#execution)
- "Citation" (#citation)
- "License" (#license)
- "Author" (#author)



Abstract

Fake news detection is an important application of graph-based machine learning, where information propagation and structural relationships can provide useful signals for classification.

This repository investigates the performance and experimental stability of a Spatial Graph Convolutional Network (GCN) on the UPFD Politifact dataset.

The study evaluates binary classification performance across five random seeds and examines the reliability of the resulting measurements under a documented experimental protocol.

Rather than introducing an unverified architectural novelty or claiming state-of-the-art performance, this work emphasizes reproducibility, transparent reporting, and critical evaluation of experimental limitations.

Research Objectives

The primary objectives are:

ID| Objective
R1| Evaluate spatial graph learning for fake news detection.
R2| Measure performance variability across random seeds.
R3| Analyze classification and ranking metrics.
R4| Document dataset partitions and experimental configuration.
R5| Examine reproducibility and evaluation limitations.

Dataset

UPFD Politifact

The experiments use the Politifact subset of the User Preference-aware Fake News Detection (UPFD) dataset.

Dataset Summary

Property| Value
Dataset| UPFD Politifact
Total graphs| 314
Training set| 62
Validation set| 31
Test set| 221
Classification task| Binary
Data representation| Graph-structured

Experimental Partition

<p align="center">
  <strong>314 Graphs</strong>
</p>Partition| Graphs| Proportion
Training| 62| 19.75%
Validation| 31| 9.87%
Testing| 221| 70.38%
Total| 314| 100%

The dataset is not redistributed in this repository unless permitted by its original license. Users should obtain the dataset from its original source and respect the applicable terms.

Methodology

The investigated model is a Spatial Graph Convolutional Network designed for graph-level binary classification.

Experimental Pipeline

UPFD Politifact Dataset
          |
          v
   Graph Preparation
          |
          v
  Feature Representation
          |
          v
  Spatial Graph Convolution
          |
          v
   Graph Classification
          |
          v
  Validation-Based Selection
          |
          v
    Final Evaluation
          |
          v
  Multi-Seed Analysis

Evaluation Metrics

The evaluation considers:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

These metrics provide complementary perspectives on classification performance, positive-class detection, and ranking quality.

Experimental Configuration

Random Seeds

Five random seeds were used:

RANDOM_SEEDS = [42, 123, 2025, 7, 21]

Model Configuration

Parameter| Configuration
Hidden dimension| 64
Learning rate| 0.001
Weight decay| 0.0001
Maximum epochs| 60
Early stopping patience| 10
Execution device| CPU

Model selection is based on validation performance.

The reported configuration should be interpreted together with the implementation and saved experiment records.

Results

Aggregate Performance

The following table presents the reported mean results across five random seeds.

Metric| Mean Performance
Accuracy| 62.62%
Precision| 60.77%
Recall| 94.16%
F1-score| 72.77%
ROC-AUC| 69.11%
PR-AUC| 67.87%

Performance Summary

Metric| Interpretation
Accuracy| Overall classification correctness
Precision| Reliability of positive predictions
Recall| Coverage of actual positive instances
F1-score| Balance between precision and recall
ROC-AUC| Ranking discrimination
PR-AUC| Precision-recall trade-off

Note: These are reported experimental observations. They should not be interpreted as guaranteed performance on independent datasets.

Scientific Interpretation

The experimental results indicate a high recall value alongside comparatively lower precision.

This suggests that the model identifies a substantial proportion of positive instances, while still producing false-positive predictions.

The reported ROC-AUC and PR-AUC indicate moderate discrimination performance.

Performance variability across random seeds is also an important consideration when interpreting the results.

The findings motivate further investigation into:

1. Model stability.
2. Sensitivity to random initialization.
3. Dataset characteristics.
4. Class imbalance.
5. Generalization to independent datasets.

Reproducibility

The repository is organized to support inspection and independent experimental verification.

The following elements are important for reproduction:

- Dataset identity and graph mapping.
- Training, validation, and test partitions.
- Feature preprocessing.
- Model architecture.
- Training hyperparameters.
- Random seed configuration.
- Model-selection procedure.
- Evaluation metrics.

Reproduction attempts should use the documented configuration and compare their results with the reported experimental records.

Limitations and Research Transparency

An important limitation concerns the historical use of the test set during exploratory experimentation.

Repeated inspection of test-set performance during development can introduce selection bias.

Therefore, the reported test metrics should not be interpreted as an unbiased estimate obtained from a completely untouched test set.

Additional limitations include:

- The relatively small number of graphs.
- Performance variability across random seeds.
- Potential sensitivity to dataset composition.
- The absence of sufficient evidence for broad cross-dataset generalization.
- The need for further independent validation.

These limitations are explicitly acknowledged to maintain scientific transparency.

Repository Structure


spatial-gnn-fake-news-detection/
│
├── src/                    # Model and implementation
├── configs/                # Experimental configurations
├── docs/                   # Research documentation
├── results/                # Experimental results
│
├── requirements.txt        # Python dependencies
├── CITATION.cff            # Citation metadata
├── LICENSE                 # MIT License
└── README.md               # Project documentation




Refer to the actual repository contents for the currently available implementation and experiment files.

Installation

1. Clone the Repository

git clone https://github.com/cheraga/spatial-gnn-fake-news-detection.git

cd spatial-gnn-fake-news-detection

2. Create a Virtual Environment

python -m venv .venv

3. Activate the Environment

Linux / macOS

source .venv/bin/activate

Windows

.venv\Scripts\activate

4. Install Dependencies

pip install -r requirements.txt

Ensure that the installed PyTorch and PyTorch Geometric versions are compatible with the implementation.

Execution

Before executing the experiments:

1. Obtain the original UPFD Politifact dataset.
2. Verify dataset paths and preprocessing settings.
3. Install the compatible dependencies.
4. Inspect the configuration files.
5. Verify the graph partitions and random seeds.

Refer to the source code and configuration files for the actual experiment execution commands.

Citation

If you use this repository in academic research, please cite the software using the metadata provided in:

"CITATION.cff"

A permanent archival citation can be added when a citable release becomes available.

License

This project is distributed under the MIT License.

See the "LICENSE" (LICENSE) file for details.

Copyright © 2026 Rafik Cheraga.

Author

Rafik Cheraga

Master's Student in Networks and Telecommunications Engineering

University of Badji Mokhtar Annaba, Algeria.

Research Interests

- Graph Neural Networks
- Fake News Detection
- Machine Learning
- Artificial Intelligence
- Network Security

GitHub: "@cheraga" (https://github.com/cheraga)

---

<p align="center">
  <sub>
    Research-oriented implementation focused on experimental evaluation,
    reproducibility, and scientific transparency.
  </sub>
</p>
