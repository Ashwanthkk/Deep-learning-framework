import  numpy as np

class Optimizer:

    def __init__(self,param,lr):
        self.param=list(param)
        self.lr=lr

    def zero_grad(self):

        for p in self.param:
            p.grad=0

    def step(self):
        raise NotImplementedError

