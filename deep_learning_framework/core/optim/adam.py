import numpy as np
from core.tensors.parameter import Parameter
from core.optim.optimizer import Optimizer


class Adam(Optimizer):

    def __init__(self, param, lr=0.001,beta=(0.9,0.999),eps=1e-8):
        super().__init__(param, lr)
        self.param=list(param)
        self.lr=lr
        self.beta1,self.beta2=beta
        self.eps=eps

        self.t=0

        self.momentum={}
        self.variance={}

        for pr in self.param:
            self.momentum[pr]=np.zeros_like(pr.data)
            self.variance[pr]=np.zeros_like(pr.data)

    def step(self):
        
        self.t+=1

        for par in self.param:
            if par.grad is None:
                continue

            grad=par.grad

            #1st Momonetum 
            self.momentum[par]=self.beta1*self.momentum[par]+(1-self.beta1)*grad

            #2nd momentum
            self.variance[par]=self.beta2*self.variance[par]+(1-self.beta2)*(grad**2)

            #bias correction 

            momentum_hat=self.momentum[par]/(1-self.beta1**self.t)
            variance_hat=self.variance[par]/(1-self.beta2**self.t)

            #update parameter 

            par.data-=self.lr*momentum_hat/(np.sqrt(variance_hat)+self.eps)

if __name__=="__main__":

    w = Parameter(np.array(0.0)) 


    opt = Adam([w], lr=0.1)

    for step in range(1, 51):
   
        loss = (w.data - 5) ** 2

        # gradient: df/dw = 2(w - 5)
        w.grad = 2 * (w.data - 5)

        opt.step()
        opt.zero_grad()

        if step % 5 == 0:
            print(f"step={step:02d} | w={w.data:.6f} | loss={loss:.6f}")