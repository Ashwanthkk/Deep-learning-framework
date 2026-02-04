import numpy as np
from  core.tensors.tensor import Tensor


"""
Activation Functions Module (Inference-Only)

This file implements basic activation functions for a mini deep learning framework
using a custom Tensor class, specifically for **inference purposes**.

Key Points:
1. These functions **do not build a computation graph**.
2. Gradients are not tracked, so backpropagation is **not possible**.
3. Designed to mirror PyTorch's `torch.nn.functional` style for forward-only usage.

Functions included:

1. relu(vector: Tensor) -> Tensor
    - Forward pass only: outputs max(0, x)
    - No gradient tracking

2. sigmoid(vector: Tensor) -> Tensor
    - Forward pass only: outputs 1 / (1 + exp(-x))
    - No gradient tracking

3. tanh(vector: Tensor) -> Tensor
    - Forward pass only: outputs tanh(x)
    - No gradient tracking

4. softmax(vector: Tensor, axis=-1) -> Tensor
    - Forward pass only: converts logits to probabilities
    - Use this during inference to get class probabilities
    - No gradient tracking

Usage Notes:
- Use these functions when performing inference after training.
- Do **not** use these for training or when you need gradients.
- This design ensures efficiency by skipping graph construction.

Example:
    x = Tensor(np.array([1.0, -2.0, 3.0]))
    y = relu(x)      # inference-only, forward pass
    z = softmax(x)   # probabilities, forward pass only
"""


def relu(vector:Tensor):

    if not isinstance(vector,Tensor):
        vector=Tensor(vector)

    out=Tensor(np.maximum(0,vector.data))
    
    return out
    
def sigmoid(vector:Tensor):

    if not isinstance(vector,Tensor):
        vector=Tensor(vector)

    sigma_out=Tensor(1/(1+np.exp(-vector.data)))
    

    return sigma_out

def tanh(vector:Tensor):
    if not isinstance(vector,Tensor):
        vector=Tensor(vector)

    out=Tensor(np.tanh(vector.data))
    
    return out


def softmax(vector: Tensor, axis=-1):
    
    exps=np.exp(vector.data - np.max(vector.data, axis=axis, keepdims=True))
    out=Tensor(exps / np.sum(exps, axis=axis, keepdims=True))

    return out
