
## Experimental Results

### Best Validation Model

The best-performing configuration was obtained using random seed 2025.

| Metric | Validation Result |
|---|---:|
| Accuracy | 93.55% |
| Precision (Class 1) | 90.00% |
| Recall (Class 1) | 100.00% |
| F1-score (Class 1) | 94.74% |
| Macro F1-score | 93.00% |
| ROC-AUC | 93.16% |
| PR-AUC | 92.44% |
| Balanced Accuracy | 92.31% |

### Confusion Matrix

| Actual / Predicted | Class 0 | Class 1 |
|---|---:|---:|
| Class 0 | 11 | 2 |
| Class 1 | 0 | 18 |

### Experimental Configuration

- Architecture: GraphSAGE
- Hidden dimension: 64
- Random seed: 2025
- Optimizer: AdamW
- Learning rate: 0.0005
- Weight decay: 0.0001
- Maximum epochs: 100
- Early stopping patience: 15
- Batch size: 16
- Selected validation threshold: 0.63
- Validation samples: 31

### Important Evaluation Note

The reported metrics represent validation performance.
They should not be interpreted as independent test-set results.

The validation set was also used for model and threshold selection.
An independent evaluation on an untouched test set is required
before making final generalization claims.
