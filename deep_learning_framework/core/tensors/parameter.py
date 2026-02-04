from core.tensors.tensor import Tensor

'''Purpose of this file is  to wrapup learnable paramaters from cnn and linear layer '''

class Parameter(Tensor):
    def __init__(self, data):
        super().__init__(data)

    __hash__ = object.__hash__
