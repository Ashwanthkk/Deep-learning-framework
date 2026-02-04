from core.tensors.tensor import Tensor,GLOBAL_REQUIRE_GRAD
from core.tensors.parameter import Parameter
import pickle

"""Basic member function that can be used for all neural network architecture"""

class Module:

    def __init__(self):
        self._module={}
        self._param={}
        self.training=True

    def train(self):
        global GLOBAL_REQUIRE_GRAD
        GLOBAL_REQUIRE_GRAD = True
        self.training = True
        return self

    def eval(self):
        global GLOBAL_REQUIRE_GRAD
        GLOBAL_REQUIRE_GRAD = False
        self.training = False
        return self

    def __setattr__(self, name, value):
        if isinstance(value,Module):
            self._module[name]=value

        elif isinstance(value,Parameter):
             self._param[name]=value

        super().__setattr__(name,value)

    def parameters(self):
        param=list(self._param.values())

        for module in self._module.values():
            param+=module.parameters()

        return param

    def state_dict(self,prefix=""):
        state_data={}

        for name,para in self._param.items():
            state_data[prefix+name]=para.data

        for name,module in self._module.items():
            module_data=module.state_dict(prefix+name+'.')
            state_data.update(module_data)

        return state_data
    
    def load_dict(self,sd,prefix=""):

        for name,tensor in self._param.items():
            key=prefix+name
            tensor.data=sd[key]

        for name, module in self._module.items():
            module.load_dict(sd,prefix+name+'.')

    
    def save(self, path):
        obj = {
            "state_dict": self.state_dict(),
            "class_to_idx": getattr(self, "class_to_idx", None)
        }
        with open(path, "wb") as f:
            pickle.dump(obj, f)


    def load(self, path):
        with open(path, "rb") as f:
            obj = pickle.load(f)

        self.load_dict(obj["state_dict"])

        if obj.get("class_to_idx") is not None:
            self.class_to_idx = obj["class_to_idx"]
            self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}



    def forward(self,*args,**kwarg):
        raise NotImplementedError
    
    def __call__(self, *args, **kwarg):
        return self.forward(*args,**kwarg)
    
