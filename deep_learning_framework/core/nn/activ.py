import numpy as np
from  core.tensors.tensor import Tensor


"""
Activation Functions Module

This file implements basic activation functions for a mini deep learning framework
using a custom Tensor class with autograd support.

Each function follows the PyTorch-style design:
1. Training functions build a computation graph using the Tensor's `_prev` and `_backward`.
2. Inference functions (like softmax) can be used without building a graph for efficiency.

Functions included:

1. relu(vector: Tensor) -> Tensor
    - Implements the ReLU activation: f(x) = max(0, x)
    - Forward pass: outputs max(0, x)
    - Backward pass: gradient is 1 where x > 0, 0 otherwise
    - Builds computation graph by setting `_prev` and `_backward`

2. sigmoid(vector: Tensor) -> Tensor
    - Implements the Sigmoid activation: f(x) = 1 / (1 + exp(-x))
    - Forward pass: outputs sigmoid(x)
    - Backward pass: gradient is s * (1 - s), where s = sigmoid(x)
    - Builds computation graph

3. tanh(vector: Tensor) -> Tensor
    - Implements the hyperbolic tangent activation: f(x) = tanh(x)
    - Forward pass: outputs tanh(x)
    - Backward pass: gradient is (1 - tanh(x)^2)
    - Builds computation graph

4. softmax(vector: Tensor, axis=-1) -> Tensor
    - Implements the Softmax activation for converting logits into probabilities
    - Forward pass: softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
    - Used mainly for inference or as part of Softmax + CrossEntropy loss
    - Graph building is optional (here included `_prev`), but gradients are usually
      computed via combined loss function for numerical stability

Usage Notes:
- All activations except softmax build the computation graph automatically, enabling
  backpropagation through `_backward`.
- For inference, softmax can be used as a forward-only function (omit `_prev` and `_backward`).
- This design mirrors PyTorch's `torch.nn.functional` style:
    * stateless functions
    * simple, modular, easy to extend
- These functions can be used inside layers (`Linear`, `Conv`) or standalone.

Example:
    x = Tensor(np.array([1.0, -2.0, 3.0]))
    y = relu(x)      # graph-aware, training mode
    z = softmax(x)   # typically forward-only especially for inference only
"""

def relu(vector:Tensor):

    if not isinstance(vector,Tensor):
        vector=Tensor(vector)

    if not vector.required_grad:
        return Tensor(np.maximum(0,vector.data))

    out=Tensor(np.maximum(0,vector.data))

    out._prev=(vector,)

    def _backward():
        vector.grad+=(out.data>0)*out.grad

    out._backward=_backward

    return out
    
def sigmoid(vector:Tensor):

    if not isinstance(vector,Tensor):
        vector=Tensor(vector)

    if not vector.required_grad:
        return Tensor(1/(1+np.exp(-vector.data)))

    sigma_out=Tensor(1/(1+np.exp(-vector.data)))
    sigma_out._prev=(vector,)

    def backward():
        vector.grad+=(sigma_out.data * (1 - sigma_out.data)) * sigma_out.grad

    sigma_out._backward=backward

    return sigma_out

def tanh(vector:Tensor):
    if not isinstance(vector,Tensor):
        vector=Tensor(vector)

    if not vector.required_grad:
        return Tensor(np.tanh(vector.data))
    
    out=Tensor(np.tanh(vector.data))
    out._prev=(vector,)

    def _backward():
        vector.grad+=(1-out.data**2)*out.grad

    out._backward=_backward
    return out


def softmax(vector: Tensor, axis=-1):
    exps=np.exp(vector.data - np.max(vector.data, axis=axis, keepdims=True))
    out=Tensor(exps / np.sum(exps, axis=axis, keepdims=True)) 
    return out

