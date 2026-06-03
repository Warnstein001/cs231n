# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is Stanford CS231n Assignment 1 — implementing image classification pipelines from scratch using NumPy. Students fill in TODO stubs across the codebase. The project works with CIFAR-10 and TinyImageNet datasets.

## Development workflow

There is no build system or test runner. All work is done inside Jupyter notebooks:

```
jupyter notebook
```

The five notebooks are worked through in this order:
1. `knn.ipynb` — k-Nearest Neighbor classifier
2. `softmax.ipynb` — Softmax linear classifier (also covers SVM)
3. `two_layer_net.ipynb` — Two-layer fully-connected network
4. `features.ipynb` — HOG/color histogram feature extraction
5. `FullyConnectedNets.ipynb` — Deep networks with batchnorm, layernorm, and dropout

Before starting, download the CIFAR-10 dataset:
```bash
cd cs231n/datasets && bash get_datasets.sh
```

To generate submission files:
```bash
bash collectSubmission.sh
```

## Architecture

### Package structure (`cs231n/`)

- **`classifiers/`** — Model implementations:
  - `k_nearest_neighbor.py` — kNN with L2 distance (3 implementations: 2-loop, 1-loop, fully vectorized)
  - `linear_classifier.py` — Base `LinearClassifier` with SGD training loop, plus `LinearSVM` and `Softmax` subclasses
  - `softmax.py` — Naive and vectorized softmax loss implementations
  - `fc_net.py` — `TwoLayerNet` (affine→relu→affine→softmax) and `FullyConnectedNet` (arbitrary-depth, with optional batchnorm/layernorm/dropout)

- **`layers.py`** — Forward/backward passes for all layer types: affine, ReLU, batch norm, layer norm, dropout, 2D convolution, 2D max pooling, spatial batch norm, spatial group norm, and SVM/softmax loss functions. Most are unimplemented stubs.

- **`layer_utils.py`** — Convenience `affine_relu_forward/backward` combining affine + ReLU.

- **`optim.py`** — SGD, SGD with momentum, RMSProp, Adam. SGD is implemented; momentum, RMSProp, and Adam are stubs for students.

- **`solver.py`** — `Solver` class encapsulating the training loop (minibatch SGD, learning rate decay, checkpointing, accuracy tracking). Looks up update rules from `optim.py` by string name (`"sgd"`, `"adam"`, etc.).

- **`data_utils.py`** — Loaders for CIFAR-10 and TinyImageNet. Returns dicts with train/val/test splits and performs mean subtraction and channel-first transposition.

- **`gradient_check.py`** — Numerical gradient computation (centered difference formula) for verifying analytic gradients.

- **`features.py`** — HOG and color histogram feature extractors for the image features notebook.

- **`vis_utils.py`** — Grid-based image visualization helpers.

### Model API contract

Models used with `Solver` must follow this interface:
- `model.params` — dict mapping param names to NumPy arrays
- `model.loss(X, y)` — if `y` is not None: returns `(loss, grads_dict)`. If `y` is None: returns classification scores (test-time forward pass)
- L2 regularization must include a factor of 0.5: `0.5 * reg * sum(W*W)`

### Data formats

- Image tensors use channel-first format: `(N, C, H, W)`
- CIFAR-10: 32×32×3 images, 10 classes, 50K train / 10K test
- Loss functions in `layers.py` take scores `(N, C)` and labels `(N,)`
