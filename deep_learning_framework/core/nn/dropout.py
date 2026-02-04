import numpy as np
from core.tensors.tensor import Tensor
from core.nn.module import Module

class Dropout(Module):

    def __init__(self,p): 
        super().__init__()
        self.p=p

    def forward(self, vector):

        #Bernoulli distribution=input vector*mask*1/(1-p)

        if not isinstance(vector,Tensor):
            raise TypeError("Expected Tensor data")
        
        if self.training:
 
            mask=np.random.binomial(1,1-self.p,size=vector.data.shape)
            out=vector.data*mask/(1-self.p)
            out=Tensor(out)

            out._mask=mask


            def _backward():
                vector.grad+=out.grad*out._mask/(1-self.p)

            
            out._backward=_backward
            out._prev=(vector,)

            return out
        
        else:
            return vector

        
if __name__=="__main__":
    x_data = np.array([[
    [[1.0, 2.0],
     [3.0, 4.0]],

    [[5.0, 6.0],
     [7.0, 8.0]],

    [[9.0, 10.0],
     [11.0, 12.0]]
    ]])

    x = Tensor(x_data)


    drop = Dropout(p=0.25)
    drop.train()

    
    out = drop.forward(x)

    print("Forward output:")
    print(out.data)
    print("\nMask:")
    print(out._mask)

     
    out.grad = np.ones_like(out.data)
                                                
                                                  
    out._backward()

    print("\nGradient wrt input (x.grad):")
    print(x.grad)
