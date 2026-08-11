# MNIST Digit Classifier (PyTorch CNN)

A convolutional neural network built from scratch in PyTorch for handwritten digit classification on the MNIST dataset, achieving **99.18% test accuracy**.

## Overview

This project implements a CNN from first principles — no pretrained backbone — to classify handwritten digits (0–9). It covers the full deep learning workflow: data loading and normalization, model architecture design, training loop, loss tracking, and evaluation.

## Architecture

- **Input:** 28×28 grayscale images, normalized (mean=0.1307, std=0.3081)
- **Conv Block 1:** Conv2d(1 → 32, kernel=3) → ReLU
- **Conv Block 2:** Conv2d(32 → 64, kernel=3) → ReLU → MaxPool2d(2) → Dropout(0.25)
- **Fully Connected:** Flatten → Linear(9216 → 128) → ReLU → Dropout(0.5) → Linear(128 → 10)
- **Output:** Log-softmax over 10 digit classes

## Training Setup

- **Optimizer:** Adam (lr=0.001)
- **Loss:** Negative Log-Likelihood Loss (NLLLoss)
- **Batch size:** 64 (train), 1000 (test)
- **Epochs:** 10

## Results

| Epoch | Loss |
|-------|------|
| 1 | 0.2159 |
| 2 | 0.0923 |
| 3 | 0.0714 |
| 4 | 0.0591 |
| 5 | 0.0491 |
| 6 | 0.0447 |
| 7 | 0.0389 |
| 8 | 0.0367 |
| 9 | 0.0308 |
| 10 | 0.0291 |

**Final Test Accuracy: 99.18%**

## Project Structure

```
mnist-digit-classifier-cnn/
├── train.py              # Model definition, training loop, evaluation
├── requirements.txt
├── README.md
└── data/                 # MNIST dataset (auto-downloaded on first run)
```

## Setup & Usage

```bash
git clone https://github.com/<your-username>/mnist-digit-classifier-cnn.git
cd mnist-digit-classifier-cnn
pip install -r requirements.txt
python train.py
```

The MNIST dataset downloads automatically via `torchvision.datasets.MNIST` on first run.

## Tech Stack

Python, PyTorch, torchvision

## Notes

This project was built to develop hands-on fluency with PyTorch fundamentals — tensor operations, `nn.Module` design, autograd, and the train/eval loop — rather than to solve a novel problem. MNIST was chosen deliberately as a well-understood benchmark to isolate and validate the implementation itself.
