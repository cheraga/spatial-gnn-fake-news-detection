
# Spatial Graph Neural Networks for Fake News Detection

A research-oriented implementation and experimental study of Spatial Graph Neural Networks for fake news detection using the UPFD Politifact dataset.

The project investigates graph-level classification using propagation graph representations, with experiments involving Graph Convolutional Networks (GCN) and GraphSAGE architectures.

The repository focuses on model implementation, experimental reproducibility, validation analysis, and transparent reporting of evaluation limitations.

---

## 1. Project Overview

Fake news detection is an important research problem due to the rapid spread of misleading information across online social networks.

Traditional machine learning approaches often focus on textual or user-level features. Graph Neural Networks provide another approach by learning from relationships and propagation structures between users and news-related entities.

This project explores spatial graph neural network architectures for fake news classification.

### Main Objectives

- Investigate spatial graph neural networks for fake news detection.
- Implement graph-level classification architectures.
- Compare GCN and GraphSAGE experimental configurations.
- Study the influence of random seeds on model performance.
- Evaluate classification performance using multiple metrics.
- Document experimental limitations and reproducibility considerations.

---

## 2. Dataset

The experiments use the UPFD Politifact dataset.

### Dataset Statistics

| Property | Value |
|---|---:|
| Dataset | UPFD Politifact |
| Total graphs | 314 |
| Fake news graphs | 157 |
| Real news graphs | 157 |
| Node feature dimension | 310 |
| Classification task | Binary |
| Graph representation | Propagation graphs |

### Dataset Splits

The experimental split documented in this repository is:

| Split | Number of Graphs |
|---|---:|
| Training | 62 |
| Validation | 31 |
| Test | 221 |
| Total | 314 |

The original split is retained for transparency and historical comparison.

**Important evaluation limitation:**

The test set was inspected during multiple exploratory development stages. Therefore, it cannot be considered an untouched independent holdout set.

The reported test metrics from the original GCN experiments should consequently be interpreted as exploratory results rather than an unbiased estimate of generalization performance.

---

## 3. Model Architectures

Two experimental directions are documented in this repository.

### 3.1 Spatial Graph Convolutional Network (GCN)

The original GCN experiment uses spatial graph convolution layers to learn node representations from graph structure and node features.

The learned node representations are aggregated into graph-level representations for binary classification.

The documented architecture includes:

- Two graph convolution layers.
- Hidden dimension of 64.
- ReLU activation.
- Dropout regularization.
- Global mean pooling.
- Global max pooling.
- A graph-level classification head.

### 3.2 Optimized GraphSAGE

A second experimental configuration investigates GraphSAGE for graph-level fake news classification.

The architecture includes:

- Two GraphSAGE convolution layers.
- Hidden dimension of 64.
- Batch normalization.
- ReLU activation.
- Dropout of 0.35.
- Global mean pooling.
- Global max pooling.
- A multilayer perceptron classification head.

GraphSAGE experiments were conducted using five random seeds to examine validation performance variability.

---

## 4. Experimental Configuration

### GraphSAGE Training Configuration

| Parameter | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 0.0005 |
| Weight decay | 0.0001 |
| Maximum epochs | 100 |
| Early stopping patience | 15 |
| Batch size | 16 |
| Gradient clipping | 2.0 |
| Hidden dimension | 64 |
| Dropout | 0.35 |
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

## 5. Experimental Results

Results are presented separately for each experimental configuration to avoid mixing different architectures and evaluation protocols.

### 5.1 Original GCN Test Results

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

These results are retained as historical experimental results.

**Interpretation:** The original GCN configuration showed high recall but relatively limited precision and substantial variability across runs.

Because the test set was inspected during exploratory development, these results should not be interpreted as an unbiased final generalization estimate.

### 5.2 Optimized GraphSAGE Validation Results

The optimized GraphSAGE configuration was evaluated on the validation set.

The best validation run was obtained with random seed 2025.

| Metric | Result |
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

| | Predicted Real | Predicted Fake |
|---|---:|---:|
| Actual Real | 11 | 2 |
| Actual Fake | 0 | 18 |

### Multi-Seed Validation Results

| Seed | Accuracy | F1-score | ROC-AUC | Threshold |
|---|---:|---:|---:|---:|
| 7 | 87.10% | 90.00% | 91.88% | 0.31 |
| 21 | 90.32% | 92.31% | 91.03% | 0.24 |
| 42 | 87.10% | 88.24% | 87.61% | 0.68 |
| 123 | 90.32% | 91.89% | 91.45% | 0.30 |
| 2025 | 93.55% | 94.74% | 93.16% | 0.63 |

**Important:** These GraphSAGE results are validation results, not independent test results.

The validation set contains only 31 graphs. Therefore, the reported metrics are sensitive to individual predictions and should be interpreted cautiously.

The best validation run is reported as a model-selection result. It does not establish equivalent performance on unseen data.

---

## 6. Evaluation Metrics

The experiments use multiple metrics to provide a broader assessment of classification performance.

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive samples detected |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Ranking performance across classification thresholds |
| PR-AUC | Precision-recall performance |
| Balanced Accuracy | Average recall across both classes |
| Confusion Matrix | Detailed classification error analysis |

Using multiple metrics is important because accuracy alone may not adequately describe model behavior.

---

## 7. Repository Structure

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
│   └── ...
│
├── src/
│   └── ...
│
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt
```

The structure above describes the intended organization. Only files actually committed to the repository should be listed as available project files.

---

## 8. Installation

### Requirements

The project uses Python and graph deep learning libraries.

The main dependencies include:

- Python
- PyTorch
- PyTorch Geometric
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

Install the dependencies using:

```bash
pip install -r requirements.txt
```

PyTorch and PyTorch Geometric installations may depend on the available operating system, hardware, and CUDA version.

Refer to their official installation instructions when necessary.

---

## 9. Running the Experiments

The exact execution commands depend on the scripts currently available in the `src/` directory.

To inspect the repository:

```bash
git clone https://github.com/cheraga/spatial-gnn-fake-news-detection.git

cd spatial-gnn-fake-news-detection

pip install -r requirements.txt
```

Then execute the appropriate training and evaluation scripts available in the repository.

The experiment configuration files and documentation describe the intended model and training settings.

---

## 10. Reproducibility

Reproducibility is an important consideration in this project.

The GraphSAGE validation experiments use five random seeds:

```text
7, 21, 42, 123, 2025
```

The validation set is used for model selection and threshold selection.

For reproducible experiments, the following information should be preserved:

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

Additional reproducibility details are documented in:

`docs/REPRODUCIBILITY.md`

---

## 11. Limitations

Several limitations should be considered when interpreting the experimental results.

### Dataset Size

The UPFD Politifact dataset contains 314 graphs.

This relatively small dataset limits the statistical strength of conclusions.

### Validation Sample Size

The validation set contains 31 graphs.

A single prediction can noticeably affect accuracy, precision, recall, and F1-score.

### Test Set Usage

The original test set was inspected during exploratory development.

Consequently, it is not considered an untouched independent holdout set.

### Random Seed Variability

Performance varies across random seeds, highlighting the importance of reporting multiple runs rather than relying on a single favorable result.

### Generalization

The validation results do not establish generalization to other datasets, platforms, or real-world fake news detection environments.

### Future Independent Evaluation

A stronger evaluation protocol should use a locked model configuration and an independent evaluation procedure.

Where source or event identifiers are available, group-aware splitting should be considered to reduce the risk of related graphs appearing across different partitions.

---

## 12. Future Work

Potential research directions include:

- Independent test evaluation using a locked experimental protocol.
- Repeated cross-validation.
- Group-aware evaluation where appropriate identifiers are available.
- Comparison with additional spatial and temporal GNN architectures.
- Ablation studies for pooling strategies.
- Analysis of model robustness.
- Confidence intervals and statistical significance analysis.
- Evaluation on additional fake news datasets.
- Investigation of explainability methods for graph-level predictions.
- Analysis of computational efficiency and scalability.

---

## 13. Dataset Reference

The project uses the UPFD framework.

Please refer to the original research:

Dou, Y., Shu, K., Xia, C., Yu, P. S., & Sun, L. (2021).

**User Preference-aware Fake News Detection.**

Proceedings of the 44th International ACM SIGIR Conference on Research and Development in Information Retrieval.

Original project:

https://github.com/safe-graph/GNN-FakeNews

---

## 14. Citation

If you use this repository in your research, please cite the software repository and the original UPFD dataset paper.

Software citation metadata is provided in:

`CITATION.cff`

If a research paper associated with this implementation becomes publicly available, its citation information can be added here.

---

## 15. License

The source code is distributed under the license specified in the `LICENSE` file, if present.

Dataset access, redistribution, and third-party components remain subject to their respective licenses and terms.

---

## 16. Author

**Rafik Cheraga**

Master's Student in Networks and Telecommunications Engineering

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

## 17. Acknowledgments

The author acknowledges the researchers behind the UPFD framework and the open-source graph learning ecosystem, including PyTorch and PyTorch Geometric.

Their work provides the foundation for the experiments documented in this repository.

---

**Research Transparency Statement**

This repository distinguishes between exploratory test results and validation-based model-selection results.

No claim of state-of-the-art performance or independent test generalization is made based solely on the reported experiments.
