import numpy as np
from core.tensors.parameter import Parameter
from core.optim.optimizer import Optimizer

class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=False, mu=0.9):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.mu = mu
        self.velocity = {p: np.zeros_like(p.data) for p in self.params} if momentum else None

    def step(self):
        for p in self.params:
            if p.grad is not None:
                if self.momentum:
                    self.velocity[p] = self.mu * self.velocity[p] + p.grad
                    p.data -= self.lr * self.velocity[p]
                else:
                    p.data -= self.lr * p.grad

    def zero_grad(self):
        for p in self.params:
            p.grad = 0


