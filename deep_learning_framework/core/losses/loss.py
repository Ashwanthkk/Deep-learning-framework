import numpy as np
from core.tensors.tensor import Tensor
from core.nn.module import Module

class MSELoss(Module):

    def __init__(self):
        super().__init__()
        

    def forward(self,input,output):
        if not isinstance(input,Tensor) or  not isinstance(output,Tensor):
            raise TypeError(f"Expected Tensor Data")
        
        if input.data.shape!=output.data.shape:
            raise ValueError(f"Shape mismatch on {input.data.shape}&{output.data.shape}")
        
        differenc=input-output

        out=(differenc**2).mean()

        return out
    
class CrossEntropyLoss(Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, label):
        if not isinstance(input, Tensor) or not isinstance(label, Tensor):
            raise TypeError("Expected Tensor data")

        shifted = input - input.max(axis=1, keepdims=True)

      
        exp_logits = shifted.exp()
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

        idx = int(label.data)
        correct_prob = probs[0, idx]

        loss = -correct_prob.log()

        return loss

    
class BCEWithLogitsLoss(Module):
    def __init__(self):
        super().__init__()

    def forward(self,input,label):
        if not isinstance(input,Tensor) or not isinstance(label,Tensor):
            raise TypeError("Expected Tensor data")
        
        z=input.data
        y=label.data

        loss_value=np.maximum(z, 0)- z * y+np.log(1+np.exp(-np.abs(z)))
        loss_value = np.sum(loss_value)
        out = Tensor(loss_value)

        def _backward():
            prob =1/(1+np.exp(-z)) 
            input.grad=prob-y

        out._backward=_backward
        out._prev=(input,)
        return out




if __name__=="__main__":
    pred = Tensor(np.array([[1.0, 2.0],[3.0, 4.0]]))

    target = Tensor(np.zeros((2, 2)))

    criterion = MSELoss()
    loss = criterion(pred, target)
    loss.backward()

    print("loss:", loss.data)
    print("grad:\n", pred.grad)