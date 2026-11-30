# FashNet – A Neural Network from Scratch

**FashNet** is a machine learning project that implements a Multilayer Perceptron (MLP) neural network from scratch using Python and NumPy to classify fashion images from the Fashion-MNIST dataset.

Unlike implementations that rely on deep learning frameworks such as TensorFlow or PyTorch, this project focuses on understanding and implementing the fundamental working of a neural network, including forward propagation, activation functions, loss calculation, backpropagation, and gradient descent.

## Project Overview

Fashion-MNIST contains 70,000 grayscale images of clothing items, divided into 10 different categories. Each image has a resolution of 28 × 28 pixels.

The objective of this project is to build, train, and evaluate a neural network that can identify the correct clothing category from an input image.

## Dataset

**Dataset:** Fashion-MNIST by Zalando Research

- Total images: 70,000
- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Image type: Grayscale
- Number of classes: 10

### Classification Categories

| Label | Category |
|---|---|
| 0 | T-shirt / Top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle Boot |

The dataset is included in the `data/` directory in CSV and IDX formats.

Original dataset: [Fashion-MNIST – Zalando Research](https://github.com/zalandoresearch/fashion-mnist)

## Neural Network Architecture

The project uses a fully connected Multilayer Perceptron (MLP) with the following architecture:

```text
Input Layer       : 784 neurons
       |
Hidden Layer 1    : 128 neurons (ReLU)
       |
Hidden Layer 2    : 64 neurons (ReLU)
       |
Output Layer      : 10 neurons (Softmax)
```

Each 28 × 28 image is flattened into 784 input features before being passed to the network.

## Key Features and Implementation

- **Data Preprocessing:** Image normalization, flattening, one-hot encoding, and training-validation splitting.
- **Weight Initialization:** He initialization for neural network weights.
- **Forward Propagation:** Calculates predictions through the network layers.
- **Activation Functions:** ReLU for hidden layers and Softmax for the output layer.
- **Loss Function:** Categorical cross-entropy with L2 regularization.
- **Backpropagation:** Calculates gradients to update network weights.
- **Optimization:** Mini-batch Stochastic Gradient Descent (SGD).
- **Model Evaluation:** Evaluates classification performance using accuracy, precision, recall, and F1-score.
- **Visualization:** Generates training curves, confusion matrix, dataset samples, and prediction visualizations.

All neural network operations and training logic are implemented using NumPy without relying on TensorFlow or PyTorch.

## Training Configuration

| Parameter | Value |
|---|---|
| Input neurons | 784 |
| Hidden layers | 128, 64 |
| Output neurons | 10 |
| Activation functions | ReLU, Softmax |
| Optimizer | Mini-batch SGD |
| Batch size | 128 |
| Epochs | 12 |
| Initial learning rate | 0.12 |
| Learning rate decay | 0.92 |
| L2 regularization | 0.0001 |

## Model Performance

The final model achieved the following results:

| Metric | Result |
|---|---:|
| Training Accuracy | 89.70% |
| Validation Accuracy | 88.00% |
| Best Validation Accuracy | 88.50% |
| Test Accuracy | **87.36%** |
| Correct Test Predictions | 8,736 / 10,000 |

The model was evaluated using the official Fashion-MNIST test dataset containing 10,000 images.

## Technologies Used

- **Programming Language:** Python
- **Numerical Computing:** NumPy
- **Data Visualization:** Matplotlib
- **Environment and Dependency Management:** uv
- **Containerization:** Docker
- **Version Control:** Git and GitHub
- **Large File Storage:** Git LFS

## Project Structure

```text
FashNet/
│
├── data/
│   ├── fashion-mnist_train.csv
│   ├── fashion-mnist_test.csv
│   ├── train-images-idx3-ubyte
│   ├── train-labels-idx1-ubyte
│   ├── t10k-images-idx3-ubyte
│   └── t10k-labels-idx1-ubyte
│
├── src/
│   └── vidha/
│       ├── data_loader.py
│       ├── network.py
│       ├── train.py
│       ├── plots.py
│       └── paths.py
│
├── plots/
├── models/
│
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
├── .gitattributes
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/vidhi285/FashNet.git
cd FashNet
```

### 2. Install uv

```bash
pip install uv
```

### 3. Install Project Dependencies

```bash
uv sync
```

### 4. Run the Project

Run the training script using the project environment:

```bash
uv run python src/vidha/train.py
```

## Results and Visualizations

The project generates visualizations to understand dataset distribution, training progress, model predictions, and classification performance.

The generated plots are available in the `plots/` directory.
---

**Developed as an academic project at Navrachana University.**
