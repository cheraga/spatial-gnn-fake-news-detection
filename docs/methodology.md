Methodology and reporting notes

Dataset

The experiment uses the Politifact subset of UPFD through the PyTorch Geometric UPFD dataset interface, with the content feature option. The observed official split sizes in the recorded run were 62 training graphs, 31 validation graphs, and 221 test graphs, totaling 314. Node feature width was 310.


Model

The spatial model applies two GCNConv layers with 64 hidden channels. ReLU is used after each graph convolution. Dropout (0.4) is applied after the first activation. Node embeddings are aggregated into graph embeddings using global mean pooling and global max pooling, concatenated, and passed to a linear binary classifier.


Optimization and selection


Optimizer: Adam

Learning rate: 0.001

Weight decay: 0.0001

Loss: BCEWithLogitsLoss with positive-class weighting computed from the training labels

Maximum epochs: 100

Early stopping patience: 15

Seeds: 42, 123, 2025, 7, 21

Checkpoint selection: lowest validation binary cross-entropy

Classification threshold: selected by validation F1


Evaluation caveats

The reported five-run mean and standard deviation describe variability across these runs on this particular split. They do not establish external generalization. The test set was used repeatedly during earlier exploratory analysis, so it must not be described as an untouched final holdout. The high mean recall and relatively low precision, together with the all-positive baseline, indicate a positive-class prediction tendency. Avoid state-of-the-art, robust, temporal, explainable, or adversarially robust claims.


Reproduction warning

This repository implementation is a clean, inspectable reconstruction from the documented experimental settings. Before claiming exact reproduction of the original frozen Colab experiment, compare it line-by-line with the original notebook and verify matching library versions, batching, checkpoint selection, loss computation, and deterministic settings. The exact original model checkpoint and per-example predictions cannot be recreated from aggregate metrics.

