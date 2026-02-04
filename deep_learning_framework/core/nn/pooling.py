import numpy as np
from  core.tensors.tensor import Tensor
from core.nn.module import Module


"""Pooling Layers Implementation (MaxPool2d,MinPool2d,MaxPool1d and MinPool1d)  
--------------------------------------------------------  

This module defines two basic 2D pooling layers used in convolutional neural networks (CNNs): 
MaxPool and MinPool of 1D and 2D dimensions. Pooling layers downsample input feature maps. They reduce spatial dimensions, lower computation, 
and help keep important features.

Classes:  
--------  

1. MaxPool2d  
-------------  
Attributes:  
- kernel_size (int): Height and width of the pooling window.  
- stride (int): Step size for sliding the pooling window over the input matrix.  

Methods:  
- forward(vector: Tensor) -> np.ndarray:  
    - Checks that the input is a Tensor.  
    - Calculates output dimensions based on input shape, kernel size, and stride:  
        out_h = (input_height - kernel_size) // stride + 1  
        out_w = (input_width  - kernel_size) // stride + 1  
    - Slides the pooling window over the input feature map and picks the maximum value in each window.  
    - Returns a downsampled 2D numpy array that represents the pooled output.  

2. MinPool2d  
-------------  
Attributes and methods are the same as MaxPool2d,
 except the forward pass selects the minimum value in each pooling window instead of the maximum.
 
3. MaxPool1d / MinPool1d
------------------------

Attributes:
- kernel_size (int): Size of the 1D pooling window.
- stride (int): Step size used when sliding the window over the input vector.

Methods:
- forward(vector: Tensor) -> np.ndarray:
    - Ensures the input is a Tensor.
    - Computes the output length using:
        out_len = (input_len - kernel_size) // stride + 1
    - Slides a 1D window across the vector with the given stride.
    - For MaxPool1d: selects the maximum value from each window.
      For MinPool1d: selects the minimum value from each window.
    - Returns a downsampled 1D numpy array containing the pooled values.

 """


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, vector):
        if not isinstance(vector, Tensor):
            vector = Tensor(vector)

        C, H, W = vector.data.shape
        out_h = (H - self.kernel_size) // self.stride + 1
        out_w = (W - self.kernel_size) // self.stride + 1

        result = np.zeros((C, out_h, out_w))
        max_idx = {}

        for c in range(C):
            for row in range(out_h):
                for col in range(out_w):
                    row_start = row * self.stride
                    row_end = row_start + self.kernel_size
                    col_start = col * self.stride
                    col_end = col_start + self.kernel_size

                    window = vector.data[c, row_start:row_end, col_start:col_end]

                    if window.size == 0:
                        raise ValueError("Pooling window is empty, check input size/kernel/stride")

                    result[c, row, col] = np.max(window)
                    max_result = np.argmax(window)
                    rr, cc = np.divmod(max_result, self.kernel_size)
                    max_idx[(c, row, col)] = (row_start + rr, col_start + cc)

        out = Tensor(result)

        if self.training:
            out._prev = (vector,)

            def _backward():
                grad_input = np.zeros_like(vector.data)
                for (c, r, col), (rr, cc) in max_idx.items():
                    grad_input[c, rr, cc] += out.grad[c, r, col]
                vector.grad += grad_input

            out._backward = _backward

        return out


class MinPool2d(Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, vector):
        if not isinstance(vector, Tensor):
            raise RuntimeError("Expected Tensor data")

        C, H, W = vector.data.shape
        out_h = (H - self.kernel_size) // self.stride + 1
        out_w = (W - self.kernel_size) // self.stride + 1

        result = np.zeros((C, out_h, out_w))
        min_idx = {}

        for c in range(C):
            for row in range(out_h):
                for col in range(out_w):
                    row_start = row * self.stride
                    row_end = row_start + self.kernel_size
                    col_start = col * self.stride
                    col_end = col_start + self.kernel_size

                    window = vector.data[c, row_start:row_end, col_start:col_end]

                    if window.size == 0:
                        raise ValueError("Pooling window is empty, check input size/kernel/stride")

                    result[c, row, col] = np.min(window)
                    min_result = np.argmin(window)
                    rr, cc = np.divmod(min_result, self.kernel_size)
                    min_idx[(c, row, col)] = (row_start + rr, col_start + cc)

        out = Tensor(result)

        if self.training:
            out._prev = (vector,)

            def _backward():
                grad_input = np.zeros_like(vector.data)
                for (c, r, col), (rr, cc) in min_idx.items():
                    grad_input[c, rr, cc] += out.grad[c, r, col]
                vector.grad += grad_input

            out._backward = _backward

        return out


class MaxPool1d(Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, vector):
        if not isinstance(vector, Tensor):
            raise RuntimeError("Expected Tensor data")

        length = vector.data.shape[0]
        out_length = (length - self.kernel_size) // self.stride + 1

        result = np.zeros(out_length)
        max_idx = {}

        for i in range(out_length):
            start = i * self.stride
            end = start + self.kernel_size
            window = vector[start:end]
            
            result[i] = float(np.max(window.data))
            max_result = np.argmax(window.data)
            max_idx[i] = start + max_result

        out = Tensor(result)

        if self.training:
            out._prev = (vector,)

            def _backward():
                grad_input = np.zeros_like(vector.data)
                for i, idx in max_idx.items():
                    grad_input[idx] += out.grad[i]
                vector.grad += grad_input

            out._backward = _backward

        return out


class MinPool1d(Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, vector):
        if not isinstance(vector, Tensor):
            raise RuntimeError("Expected Tensor data")

        length = vector.data.shape[0]
        out_length = (length - self.kernel_size) // self.stride + 1

        result = np.zeros(out_length)
        min_idx = {}

        for i in range(out_length):
            start = i * self.stride
            end = start + self.kernel_size
            window = vector[start:end]
            result[i] = float(np.min(window.data))
            min_result = np.argmin(window.data)
            min_idx[i] = start + min_result

        out = Tensor(result)

        if self.training:
            out._prev = (vector,)

            def _backward():
                grad_input = np.zeros_like(vector.data)
                for i, idx in min_idx.items():
                    grad_input[idx] += out.grad[i]
                vector.grad += grad_input

            out._backward = _backward

        return out

