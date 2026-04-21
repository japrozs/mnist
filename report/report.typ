#set document(title: "MNIST Classification: MLP and CNN from Scratch")
#set page(margin: (x: 2.5cm, y: 2.5cm), numbering: "1")
#set text(font: "New Computer Modern", size: 11pt)
#set heading(numbering: "1.")
#set par(justify: true, leading: 0.75em)
#show heading.where(level: 1): it => {
  v(1em)
  it
  v(0.5em)
}

// title page
#align(center)[
  #v(3cm)
  #text(size: 20pt, weight: "bold")[MNIST Digit Classification]
  #v(0.5cm)
  #text(size: 14pt)[Implementing MLP and CNN from Scratch]
  #v(1cm)
  #text(size: 11pt, fill: gray)[Project Report]
  #v(0.5cm)
  #text(size: 11pt)[Alex Henriquez · Japroz Singh]
  #v(0.3cm)
  #text(size: 11pt, fill: gray)[#datetime.today().display("[month repr:long] [year]")]
  #v(3cm)
]

#pagebreak()

// table of contents
#outline(indent: true)

#pagebreak()

// ─────────────────────────────────────────
= Introduction

== Background and Motivation

Handwritten digit recognition is one of the most well-studied problems in machine learning and computer vision. The MNIST dataset, consisting of 70,000 greyscale images of handwritten digits (0–9), has served as a standard benchmark for evaluating classification algorithms since its introduction by LeCun et al. in 1998.

Modern deep learning frameworks such as PyTorch and TensorFlow abstract away the mathematical details of neural network training. While this is convenient in practice, it limits understanding of the underlying mechanics. This project aims to bridge that gap by implementing two neural network architectures — a Multi-Layer Perceptron (MLP) and a Convolutional Neural Network (CNN) — entirely from scratch using only NumPy.

== Problem Definition

Given an input image of a handwritten digit (28×28 pixels, greyscale), the task is to correctly classify it as one of ten digit classes (0–9). This is a ten-class supervised classification problem.

== System Overview

Two models are implemented and evaluated:

- *MLP*: A fully connected two-layer network that treats each image as a flat 784-dimensional vector.
- *CNN*: A network with a single convolutional layer followed by a fully connected output layer, exploiting the spatial structure of images.

Both models are trained using mini-batch gradient descent with cross-entropy loss and evaluated on the standard MNIST test set of 10,000 images.

// ─────────────────────────────────────────
= Methodology

== Data Loading and Preprocessing

The MNIST dataset is loaded using PyTorch's `torchvision` library purely for convenience of data access. Images are converted to tensors and normalised from the original $[0, 255]$ range to $[-1, 1]$ using:

$ x' = frac(x - 0.5, 0.5) $

Data is batched into mini-batches of 128 samples using a `DataLoader` with shuffling enabled for training and disabled for testing.

== Multi-Layer Perceptron (MLP)

=== Architecture

The MLP consists of:
- *Input layer*: 784 neurons (28×28 flattened)
- *Hidden layer*: 128 neurons with sigmoid activation
- *Output layer*: 10 neurons with softmax activation

=== Forward Propagation

$ z_1 = X W_1 + b_1 $
$ a_1 = sigma(z_1) = frac(1, 1 + e^(-z_1)) $
$ z_2 = a_1 W_2 + b_2 $
$ hat(y) = "softmax"(z_2) = frac(e^(z_2), sum e^(z_2)) $

=== Loss Function

Cross-entropy loss is used:

$ L = -frac(1, m) sum_(i=1)^m log(hat(y)_(i, y_i)) $

=== Backpropagation

Gradients are computed analytically and weights are updated via gradient descent:

$ frac(diff L, diff z_2) = hat(y) - "one_hot"(y) $
$ frac(diff L, diff W_2) = a_1^T dot frac(diff L, diff z_2) $
$ frac(diff L, diff z_1) = (frac(diff L, diff z_2) dot W_2^T) dot sigma'(z_1) $
$ W <- W - eta dot frac(diff L, diff W) $

where $eta = 0.01$ is the learning rate.

== Convolutional Neural Network (CNN)

=== Architecture

The CNN consists of:
- *Input*: 28×28 greyscale image
- *Conv layer*: single 3×3 learnable kernel, stride 1, no padding → 26×26 feature map
- *ReLU activation*
- *Flatten*: 676 neurons (26×26)
- *Output layer*: 10 neurons with softmax activation

=== Forward Propagation

The convolution operation for output position $(i, j)$ is:

$ "conv"(i,j) = sum_(p,q) X[i{:}i+k,\ j{:}j+k] dot K $

$ a = "ReLU"("conv") = max(0, "conv") $

$ hat(y) = "softmax"("flat"(a) dot W + b) $

=== Backpropagation

Gradients flow back through the softmax and fully connected layer identically to the MLP. The kernel gradient is computed as:

$ frac(diff L, diff K_(p,q)) = frac(1, m) sum "region"_(p,q) dot delta_"conv" $

where $delta_"conv"$ is the upstream gradient masked by the ReLU derivative.

// ─────────────────────────────────────────
= Evaluation

== Experimental Settings

#table(
  columns: (auto, auto, auto),
  inset: 8pt,
  align: left,
  stroke: 0.5pt,
  [*Spec*], [*MLP*], [*CNN*],
  [Epochs], [30], [30],
  [Batch size], [128], [128],
  [Learning rate], [0.01], [0.01],
  [Hidden / Kernel], [128 neurons], [3×3 kernel],
  [Activation], [Sigmoid], [ReLU],
  [Output], [Softmax], [Softmax],
)

== Results

#table(
  columns: (auto, auto, auto),
  inset: 8pt,
  align: left,
  stroke: 0.5pt,
  [*Model*], [*Final Train Loss*], [*Test Accuracy*],
  [MLP], [142.57], [91.92%],
  [CNN], [190.66], [89.38%],
)

== Observations and Inferences

*MLP convergence*: The MLP loss drops steeply in the first five epochs (from 1069 to 453), then continues to decrease gradually, reaching 142.57 by epoch 30. The test accuracy of 91.92% is strong for a simple two-layer network on MNIST.

*CNN convergence*: The CNN starts with a similar initial loss (1014) but converges more slowly, plateauing around 190 by epoch 30. Test accuracy of 89.38% is slightly lower than the MLP despite CNNs being generally well-suited to image tasks.

*Why CNN underperforms here*: This implementation uses a single 3×3 kernel with no pooling, which limits the representational capacity of the convolutional stage. The MLP benefits from its larger number of trainable parameters (128 hidden neurons × 784 inputs). A deeper CNN with multiple kernels and pooling layers would be expected to outperform the MLP.

// ─────────────────────────────────────────
= Learning Outcomes

== Tasks Accomplished

#table(
  columns: (auto, 1fr),
  inset: 8pt,
  align: left,
  stroke: 0.5pt,
  [*Member*], [*Contributions*],
  [Japroz Singh], [Implemented MLP forward and backward pass, training loop, loss function.],
  [Alex Henriquez], [Implemented CNN convolution, ReLU backpropagation, evaluation pipeline.],
)

== Lessons Learned

*On implementation*: Manually deriving and implementing backpropagation — especially through the convolution layer — gave a much deeper understanding of how gradients flow through a network than reading about it alone. Small bugs in the gradient computation (e.g. forgetting to divide by batch size $m$) had a significant impact on training stability.

*On experimentation*: Hyperparameter choices such as learning rate and hidden size meaningfully affect convergence speed and final accuracy. Running ablations and logging losses per epoch is essential for diagnosing training issues.

*On teamwork*: Dividing implementation tasks by model component worked well, but required clear communication about shared utilities (e.g. the `cross_entropy` and `softmax` functions used in both models). Code reviews between members helped catch indexing errors early.

== Challenges

The most difficult part was implementing backpropagation through the convolutional layer, as it required carefully tracking which input regions contributed to each output position and routing gradients back through them correctly. Getting the kernel gradient shape and region slicing to match took significant debugging
