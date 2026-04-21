# MNIST Digit Classifier

Handwritten digit classification on the MNIST dataset using two neural networks implemented from scratch in NumPy — a Multi-Layer Perceptron (MLP) and a Convolutional Neural Network (CNN).

---

## Models

| Model | Architecture                       | Activation        | Test Accuracy |
| ----- | ---------------------------------- | ----------------- | ------------- |
| MLP   | 784 -> 128 -> 10                   | Sigmoid + Softmax | 91.92%        |
| CNN   | Conv(3×3) -> ReLU -> Flatten -> 10 | ReLU + Softmax    | 89.38%        |

---

## Project Structure

```
.
├── mlp.py          # MLP implementation and training
├── cnn.py          # CNN implementation and training
├── read_MNIST.py   # Data loading and preprocessing
└── data/           # MNIST dataset (auto-downloaded)
```

---

## Requirements

```bash
pip install numpy torch torchvision
```

> PyTorch is used only for data loading. All forward and backward passes are implemented in NumPy.

---

## Usage

Train and evaluate the MLP:

```bash
python mlp.py
```

Train and evaluate the CNN:

```bash
python cnn.py
```

Both scripts will print the loss at each epoch and the final test accuracy.

---

## Training Details

| Setting       | Value                    |
| ------------- | ------------------------ |
| Epochs        | 30 (MLP) · 5 (CNN)       |
| Batch size    | 128                      |
| Learning rate | 0.01                     |
| Loss function | Cross-entropy            |
| Optimiser     | Vanilla gradient descent |

---

## Results

```
MLP — Epoch 30 Loss: 142.57 | Test Accuracy: 91.92%
CNN — Epoch  5 Loss: 448.81 | Test Accuracy: 89.38%
```
