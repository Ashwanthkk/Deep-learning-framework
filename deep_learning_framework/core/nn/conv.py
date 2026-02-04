from core.tensors.tensor import Tensor
from core.nn.module import Module
from core.tensors.parameter import Parameter
import numpy as np


def im2col(img, kernel_size, stride):
    C, H, W = img.shape
    kH, kW = kernel_size, kernel_size

    out_h = (H - kH) // stride + 1
    out_w = (W - kW) // stride + 1

    cols = []
    for y in range(0, out_h * stride, stride):
        for x in range(0, out_w * stride, stride):
            patch = img[:, y:y+kH, x:x+kW]
            cols.append(patch.reshape(-1))

    return np.stack(cols, axis=0) 

class Conv2d(Module):

    """
2D Convolution Layer (Conv2d) Implementation

This layer performs a 2D convolution operation over an input tensor (image or feature map)
with multiple learnable kernels (filters), followed optionally by bias addition.

Key attributes:
- in_channels (int): Number of input channels (e.g., 3 for RGB images).
- out_channels (int): Number of output channels (number of filters).
- kernel_size (int): Height and width of the square convolution kernel.
- stride (int): Step size for sliding the kernel over the input spatial dimensions.
- padding (int): Number of pixels to pad the input on all sides to control output size.
- weight (Tensor): Learnable convolution kernels of shape (out_channels, in_channels, kernel_size, kernel_size).
- bias (Tensor): Learnable biases for each output channel.

Forward Pass:
1. Optionally pads the input to maintain spatial dimensions.
2. Iterates over each output channel, and for each spatial location:
   a. Extracts the corresponding input region.
   b. Computes element-wise multiplication with the kernel and sums the result.
   c. Adds the bias term.
   d. Stores intermediate region information in a cache (if gradient tracking is enabled).
3. Returns a Tensor representing the convolved output.

Backward Pass:
- When required_grad=True, the layer builds a computation graph for automatic differentiation.
- Gradients w.r.t input, weights, and biases are calculated during backpropagation using the cached regions.

Usage:
- Supports both training (required_grad=True) and inference (required_grad=False).
- Integrates seamlessly with other layers, activation functions, and pooling operations in the CNN pipeline.
"""

    
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        scale = np.sqrt(2 / (in_channels * kernel_size * kernel_size))
        self.weight = Parameter(np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * scale)
        self.bias = Parameter(np.zeros(out_channels))

    def forward(self, x: Tensor):
        
        if not isinstance(x, Tensor):
            x = Tensor(x)

        if self.padding > 0:
            x_data = np.pad(x.data,((0, 0), (self.padding, self.padding), (self.padding, self.padding)))
        else:
            x_data = x.data

        cols = im2col(x_data, self.kernel_size, self.stride)
        cols_T = Tensor(cols) 

        W = self.weight.reshape(self.out_channels, -1) 

        out = cols_T @ W.T + self.bias  
        out = out.T  
        OH = (x_data.shape[1] - self.kernel_size) // self.stride + 1
        OW = (x_data.shape[2] - self.kernel_size) // self.stride + 1

        return out.reshape(self.out_channels, OH, OW)
        
   # def parameters(self):
        return [self.weight, self.bias] 


if __name__=="__main__":
    
    
    rgb_image = np.stack([
        np.arange(1, 26).reshape(5,5),         
        np.arange(26, 51).reshape(5,5),       
        np.arange(51, 76).reshape(5,5)        
    ], axis=0) 

    in_channels = 3        
    out_channels = 2      
    kernel_size = 3       
    stride = 1           
    padding = 0           


    conv = Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
    conv.eval()

  
    output = conv(rgb_image)

    print("Output shape:", output.data.shape)
    print(output.data)

