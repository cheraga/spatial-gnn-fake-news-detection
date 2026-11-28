
# Spatial GNN for Fake News Detection

A Graph Neural Network-based approach for fake news detection using spatial graph learning and graph-level classification.

This project investigates the use of Graph Neural Networks (GNNs) to distinguish between real and fake news by learning structural representations from news propagation graphs.

The implementation explores multiple GNN architectures, including Graph Convolutional Networks (GCN), GraphSAGE, and Graph Attention Networks (GAT).

---

## Project Overview

Fake news detection is an important research problem in social networks and online information systems.

Traditional machine learning approaches often rely on manually extracted features or textual representations. However, news propagation can also provide valuable structural information.

This project investigates graph-based learning techniques to capture structural patterns and improve fake news classification.

Each news item is represented as a graph, where nodes represent entities in the propagation structure and edges represent relationships between them.

A Graph Neural Network processes these graphs and produces graph-level representations for binary classification.

---

## Research Objectives

The main objectives of this project are:

- Investigate spatial Graph Neural Networks for fake news detection.
- Compare GCN, GraphSAGE, and GAT architectures.
- Learn graph-level representations from news propagation graphs.
- Explore graph pooling strategies.
- Improve classification performance through model optimization.
- Evaluate model performance using multiple classification metrics.
- Study the impact of random initialization on model stability.

---

## Dataset

The experiments use the UPFD (User Preference-aware Fake News Detection) dataset.

The dataset contains news propagation graphs designed for fake news detection research.

Each graph contains:

- Node features.
- Edge connectivity information.
- A graph-level class label.

The classification task is binary:

| Label | Description |
|---|---|
| 0 | Real News |
| 1 | Fake News |

### Dataset Split

The current experimental configuration uses:

| Split | Number of Graphs |
|---|---:|
| Training | 62 |
| Validation | 31 |
| Test | 221 |
| Total | 314 |

The validation set is used for model selection and threshold optimization.

**Evaluation note:** The test set has been used during previous exploratory experiments. Therefore, its results should not be considered an untouched independent final evaluation.

---

## Model Architectures

The project investigates three spatial graph learning architectures.

### 1. Graph Convolutional Network (GCN)

GCN learns node representations by aggregating information from neighboring nodes.

### 2. GraphSAGE

GraphSAGE learns node representations through neighborhood aggregation and supports inductive graph representation learning.

### 3. Graph Attention Network (GAT)

GAT uses attention mechanisms to assign different importance weights to neighboring nodes.

---

## Optimized GraphSAGE Architecture

The best validation configuration obtained in the current experiments uses a two-layer GraphSAGE architecture.

The architecture consists of:

1. GraphSAGE convolution layer.
2. Batch Normalization.
3. ReLU activation.
4. Dropout regularization.
5. Second GraphSAGE convolution layer.
6. Batch Normalization.
7. ReLU activation.
8. Global Mean Pooling.
9. Global Max Pooling.
10. Feature concatenation.
11. Fully connected classification head.
12. Binary classification output.

The graph representation combines mean and maximum pooling to capture complementary structural information.

---

## Experimental Configuration

The best validation configuration used the following hyperparameters:

| Parameter | Value |
|---|---:|
| Architecture | GraphSAGE |
| Hidden Dimension | 64 |
| Random Seed | 2025 |
| Optimizer | AdamW |
| Learning Rate | 0.0005 |
| Weight Decay | 0.0001 |
| Maximum Epochs | 100 |
| Early Stopping Patience | 15 |
| Batch Size | 16 |
| Selected Threshold | 0.63 |

The training procedure includes:

- Multiple random seed experiments.
- Early stopping based on validation loss.
- Class imbalance handling using weighted binary cross-entropy.
- Validation-based threshold selection.
- Gradient clipping.

---

## Experimental Results

### Best Validation Performance

The best-performing configuration was obtained using random seed 2025.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 93.55% |
| Precision (Class 1) | 90.00% |
| Recall (Class 1) | 100.00% |
| F1-score (Class 1) | 94.74% |
| Macro F1-score | 93.00% |
| Weighted F1-score | 93.00% |
| ROC-AUC | 93.16% |
| PR-AUC | 92.44% |
| Balanced Accuracy | 92.31% |

### Validation Confusion Matrix

| Actual / Predicted | Real News (0) | Fake News (1) |
|---|---:|---:|
| Real News (0) | 11 | 2 |
| Fake News (1) | 0 | 18 |

The model correctly classified 29 out of 31 validation graphs.

### Multi-Seed Validation Results

Five random seeds were evaluated to investigate the effect of random initialization.

| Random Seed | Accuracy | F1-score | ROC-AUC |
|---:|---:|---:|---:|
| 7 | 87.10% | 90.00% | 91.88% |
| 21 | 90.32% | 92.31% | 91.03% |
| 42 | 87.10% | 88.24% | 87.61% |
| 123 | 90.32% | 91.89% | 91.45% |
| 2025 | 93.55% | 94.74% | 93.16% |

Seed 2025 achieved the best validation performance among the five evaluated configurations.

---

## Evaluation Metrics

The project uses several metrics to evaluate classification performance.

- **Accuracy:** Overall proportion of correctly classified graphs.
- **Precision:** Proportion of predicted positive samples that are correct.
- **Recall:** Proportion of actual positive samples correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Ability of the model to distinguish between the two classes.
- **PR-AUC:** Area under the precision-recall curve.
- **Balanced Accuracy:** Average recall across both classes.

These metrics provide a more comprehensive evaluation than accuracy alone, particularly when class distributions are imbalanced.

---

## Technologies and Libraries

The project is implemented using Python and deep learning libraries.

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| PyTorch Geometric | Graph neural networks |
| NumPy | Numerical operations |
| Scikit-learn | Model evaluation |
| Matplotlib | Visualization |
| Pandas | Data analysis |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/cheraga/spatial-gnn-fake-news-detection.git
cd spatial-gnn-fake-news-detection
```

Install the required dependencies:

```bash
pip install torch
pip install torch-geometric
pip install numpy pandas scikit-learn matplotlib
```

For GPU support, install the PyTorch version compatible with your CUDA environment.

---

## Project Structure

```text
spatial-gnn-fake-news-detection/
│
├── README.md
│
├── notebooks/
│   └── spatial_gnn_fake_news_detection.ipynb
│
├── results/
│   ├── validation_metrics.json
│   └── confusion_matrix.png
│
├── models/
│   └── best_graphsage_model.pt
│
├── requirements.txt
│
└── CITATION.cff
```

The structure above describes the recommended organization of the repository. Include only files that actually exist in the repository.

---

## Reproducibility

The experiments use multiple random seeds to examine performance variation.

The best validation configuration is associated with seed 2025.

Reproducibility requires:

- The same dataset version.
- The same data preprocessing procedure.
- The same train-validation-test split.
- The same model architecture.
- The same hyperparameters.
- The same software environment.

The reported validation results should be interpreted in the context of the current experimental split.

---

## Limitations

The current experiments have several limitations:

1. The dataset contains a relatively small number of graphs.
2. The validation set contains only 31 graphs.
3. Model and threshold selection were performed using the validation set.
4. Previous exploratory experiments involved the test set.
5. Independent external evaluation is still required.
6. Results may vary across random seeds and data splits.

Further experiments are needed to establish the generalization capability of the proposed approach.

---

## Future Work

Potential directions for future research include:

- Group-aware data splitting.
- Independent external validation.
- Larger fake news detection datasets.
- Improved graph representation learning.
- Temporal graph neural networks.
- Attention-based graph aggregation.
- Explainable graph neural networks.
- Robustness evaluation.
- Cross-dataset generalization.
- Computational efficiency analysis.

---

## Research Status

This repository contains an experimental implementation of spatial Graph Neural Networks for fake news detection.

The current best configuration achieved:

- 93.55% validation accuracy.
- 94.74% validation F1-score.
- 93.16% validation ROC-AUC.

These values represent validation results and are not claims of independent test performance or state-of-the-art superiority.

---

## Author

**Rafik Cheraga**

Master's Student in Networks and Telecommunications Engineering

University of Badji Mokhtar Annaba  
Algeria

GitHub: [@cheraga](https://github.com/cheraga)

---

## License

This project is intended for academic and research purposes.

A formal open-source license should be added to the repository before granting explicit reuse and redistribution permissions.

---

## Acknowledgments

The project uses the UPFD fake news detection dataset and the PyTorch Geometric ecosystem for graph-based deep learning experiments.

Thanks to the researchers and developers who made these resources available to the research community.
