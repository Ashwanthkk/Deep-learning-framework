# Deep Learning Framework from Scratch (NumPy)

A minimal deep learning framework implemented **from scratch using NumPy**, with a current focus on **Convolutional Neural Networks (CNNs)**.

This project is built to understand how convolution, forward propagation, and backpropagation work internally without using high-level deep learning libraries such as TensorFlow or PyTorch.

---

## Important Note (Read This First)

⚠️ **Current Limitation**  
This framework **only supports Convolutional layers at the moment**.



---

## Motivation

Most deep learning libraries hide the internal mechanics of convolution behind optimized kernels.
This project exists to:

- Understand convolution mathematically and programmatically
- Implement forward and backward passes manually
- Learn how gradients flow through convolution filters
- Build CNNs from first principles using NumPy only

---

## Current Features

- NumPy-only implementation
- Manual convolution operation
- Forward propagation for Conv layers
- Backpropagation for Conv layers

- Educational and readable code
-  Automatic differentiation
-  Fully Connected (Dense) layers
- Pooling layers


---

## Supported Components

### Layers
- Convolutional Layer (Conv2D)

### Activations
- ReLU (used with convolution)

### Loss Functions
- Mean Squared Error (basic implementation)

### Optimizers
- Basic Gradient Descent

---

## Not Supported Yet


- Batch Normalization
- GPU acceleration


These features will be added incrementally after solidifying the convolution core.

---



