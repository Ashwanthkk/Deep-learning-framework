import numpy as np
import time
from  core.tensors.tensor import Tensor
from core.nn.module import Module
from core.tensors.parameter import Parameter

class Linear(Module):
    
    def __init__(self,in_feature,out_feature):
        super().__init__()

        self.in_feature=in_feature
        self.out_feature=out_feature

        self.limit_tensor=np.sqrt(6/(in_feature+out_feature))
        self.weight_tensor=Parameter(np.random.uniform(-self.limit_tensor,self.limit_tensor,(out_feature,in_feature)))
        self.bias_tensor=Parameter(np.zeros(out_feature))

    def forward(self,vector):


        if not isinstance(vector,Tensor):
            vector=Tensor(vector)

        if vector.data.ndim==1:
            vector=Tensor(vector.data.reshape(1, -1))

        if self.training:
            out_tensor=vector@self.weight_tensor.T+self.bias_tensor
            self._input=vector

            def _backward():
                grad = out_tensor.grad  

             
                if grad.ndim == 1:
                    grad = grad.reshape(1, -1)

                x = self._input.data 
                W = self.weight_tensor.data  

                
                # Compute dL/dW(loss wrt to weight )
                self.weight_tensor.grad += grad.T @ x

                # Compurte dL/db (loss wrt to bias)
                self.bias_tensor.grad += grad.sum(axis=0)

                # Compute dL/dx (loss wrt to input vector)
                dx = grad @ W

                self._input.grad += dx


            out_tensor._prev=(self.weight_tensor,self.bias_tensor,self._input)
            out_tensor._backward=_backward
            return out_tensor

        else:
            out=vector.data @ self.weight_tensor.data.T + self.bias_tensor.data
            return Tensor(out)
        
    
   # def parameters(self):
        return [self.weight_tensor, self.bias_tensor]


if __name__=="__main__":

    def test_linear_large_input_time():
        batch_size = 4
        channels = 3
        height, width = 224, 224

        images = np.random.rand(batch_size, channels, height, width).astype(np.float32)

        
        flattened_images = images.reshape(batch_size, -1) 

        print("Input shape:", flattened_images.shape)

       
        linear_layer = Linear(in_feature=flattened_images.shape[1], out_feature=1024).train()

      
        input_tensor = Tensor(flattened_images)

        start_time = time.time()
        output = linear_layer(input_tensor)
        end_time = time.time()

        print("Output shape:", output.data.shape)
        print(f"Time taken for forward pass: {end_time - start_time:.4f} seconds")

    test_linear_large_input_time()





