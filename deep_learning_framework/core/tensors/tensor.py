import numpy as np

GLOBAL_REQUIRE_GRAD = True

class Tensor:
    """A minimal automatic differentiation engine similar to micrograd.

    This implementation builds a dynamic computation graph during the forward pass.
    Each Tensor stores:

        - its numerical value (data) - its gradient (grad)
        - references to parent tensors (_prev) - a local backward function (_backward)

    When mathematical operations are applied (+, -, *, /, **), 
    a new Tensor is created and connected to its operands, forming a directed acyclic graph (DAG) in memory.

    Backpropagation is performed by traversing this graph in reverse (topological order) and calling each node's _backward() function, 
    which accumulates gradients into the .grad attributes of all tensors that contributed to the final output."""
    

    def __init__(self, data):
        self.data = np.array(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.required_grad = GLOBAL_REQUIRE_GRAD
        self._backward = lambda: None
        self._prev = ()

    @staticmethod
    def _reduce_grad(grad, shape):
        grad = np.asarray(grad)

        '''Function to avoid shape mismatch during backpropogation.
        Note:This function only supports 2d image strictly .The purpose is to avoid scalar shape that 
        occures during backpropogation and reduce shape if output dimension is greater than original 
        image dimension '''

        if grad.ndim == 0:
            return np.ones(shape) * grad

      
        if grad.shape == shape:
            return grad

        
        while grad.ndim > len(shape):
            grad = grad.sum(axis=0)


        for axis in range(len(shape)):
            if shape[axis] == 1 and grad.shape[axis] > 1:
                grad = grad.sum(axis=axis, keepdims=True)

        return np.broadcast_to(grad, shape)


    # ********** Arithmetic operators overloader for tensor **********

    def __add__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data + other.data)
        if self.required_grad or other.required_grad:
            out._prev = (self, other)
            def _backward():
                self.grad += Tensor._reduce_grad(out.grad, self.data.shape)
                other.grad += Tensor._reduce_grad(out.grad, other.data.shape)
            out._backward = _backward
        return out
    
    def __neg__(self):
        out = Tensor(-self.data)
        if self.required_grad:
            out._prev = (self,)
            def _backward():
                self.grad += Tensor._reduce_grad(-out.grad, self.data.shape)
            out._backward = _backward
        return out


    def __sub__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data - other.data)
        if self.required_grad or other.required_grad:
            out._prev = (self, other)
            def _backward():
                self.grad += Tensor._reduce_grad(out.grad, self.data.shape)
                other.grad += Tensor._reduce_grad(-out.grad, other.data.shape)
            out._backward = _backward
        return out


    def __mul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data * other.data)
        if self.required_grad or other.required_grad:
            out._prev = (self, other)

            def _backward():
                self.grad += Tensor._reduce_grad(out.grad * other.data, self.data.shape)
                other.grad += Tensor._reduce_grad(out.grad * self.data, other.data.shape)

            out._backward = _backward
        return out

    def __truediv__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data / other.data)

        if self.required_grad or other.required_grad:
            out._prev = (self, other)

            def _backward():
                
                # d/dx (x / y) = 1 / y
                self.grad += Tensor._reduce_grad(out.grad / other.data,self.data.shape)

                # d/dy (x / y) = -x / y^2
                other.grad += Tensor._reduce_grad(out.grad * (-self.data / (other.data ** 2)),other.data.shape)

            out._backward = _backward

        return out


    def __pow__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data ** other.data)

        if self.required_grad or other.required_grad:
            out._prev = (self, other)

            def _backward():
                eps = 1e-12 
                safe_log=np.clip(self.data,eps,None)
                grad_self = out.grad * (other.data * self.data ** (other.data - 1))
                grad_other = out.grad * (out.data * np.log(safe_log))

                
                self.grad += Tensor._reduce_grad(grad_self, self.data.shape)
                other.grad += Tensor._reduce_grad(grad_other, other.data.shape)

            out._backward = _backward

        return out



    # ********** Matrix multiplication (2D only) **********

    def matmul(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data @ other.data)

        if self.required_grad or other.required_grad:
            out._prev = (self, other)

            def _backward():
                self.grad += Tensor._reduce_grad(out.grad @ other.data.T, self.data.shape)
                other.grad += Tensor._reduce_grad(self.data.T @ out.grad, other.data.shape)
            out._backward = _backward

        return out

    def __matmul__(self, other):
        return self.matmul(other)

    # ******************Relational operator overloader ******************

    def __lt__(self, other):
        return self.data < (other.data if isinstance(other, Tensor) else other)

    def __le__(self, other):
        return self.data <= (other.data if isinstance(other, Tensor) else other)

    def __gt__(self, other):
        return self.data > (other.data if isinstance(other, Tensor) else other)

    def __ge__(self, other):
        return self.data >= (other.data if isinstance(other, Tensor) else other)

    def __eq__(self, other):
        return self.data == (other.data if isinstance(other, Tensor) else other)

    def __ne__(self, other):
        return self.data != (other.data if isinstance(other, Tensor) else other)

    # ********** Slicing **********

    def __getitem__(self, idx):
        sliced_data = self.data[idx]
        out = Tensor(sliced_data)

        if self.required_grad:
            out._prev = (self,)

            def _backward():
                grad_full = np.zeros_like(self.data)
                grad_full[idx] += out.grad
                self.grad += grad_full
           
            out._backward = _backward
        return out

    def __setitem__(self, idx, value):
        if isinstance(value, Tensor):
            value = value.data
        self.data[idx] = value

    # ********** Printing **********
    
    def __repr__(self):
        return f"Tensor({self.data.tolist()}, shape={self.data.shape})"

    # ********** Vector manipulations **********

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims))

        if self.required_grad:
            out._prev = (self,)

            def _backward():
                grad = out.grad
                if axis is not None and not keepdims:
                    grad = np.expand_dims(grad, axis)
                self.grad += np.broadcast_to(grad, self.data.shape)
            out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        out = Tensor(self.data.mean(axis=axis, keepdims=keepdims))
        if self.required_grad:
            out._prev = (self,)
            def _backward():
                grad = out.grad / np.prod(self.data.shape if axis is None else np.array(self.data.shape)[axis])
                if axis is not None and not keepdims:
                    grad = np.expand_dims(grad, axis)
                self.grad += np.broadcast_to(grad, self.data.shape)
            out._backward = _backward
        return out

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape))
        if self.required_grad:
            out._prev = (self,)
            def _backward():
                self.grad += out.grad.reshape(self.data.shape)
            out._backward = _backward
        return out

    def transpose(self, axes=None):
        out = Tensor(self.data.transpose(axes))
        if self.required_grad:
            out._prev = (self,)
            def _backward():
                self.grad += out.grad.transpose(np.argsort(axes) if axes is not None else None)
            out._backward = _backward
        return out
    
    def max(self, axis=None, keepdims=False):
        out_data = np.max(self.data, axis=axis, keepdims=keepdims)
        out = Tensor(out_data)

        if self.required_grad:
            out._prev = (self,)
            def _backward():
                mask = (self.data == out_data)
                grad = out.grad
                if axis is not None and not keepdims:
                    grad = np.expand_dims(grad, axis)
                self.grad += mask * grad
            out._backward = _backward

        return out
    
    def argmax(self, axis=None):
        return int(self.data.argmax(axis))

    def log(self):
        eps = 1e-12
        out_data = np.log(self.data + eps)
        out = Tensor(out_data)

        if self.required_grad:
            out._prev = (self,)
            def _backward():
                self.grad += out.grad / (self.data + eps)
            out._backward = _backward

        return out
    
    def exp(self):
        out_data = np.exp(self.data)
        out = Tensor(out_data)

        if self.required_grad:
            out._prev = (self,)
            def _backward():
                self.grad += out.grad * out_data
            out._backward = _backward

        return out



    @property
    def T(self):
        return self.transpose()
    
    
    def flatten(self, start_dim=0, end_dim=-1):
       
        shape = self.data.shape
        if end_dim < 0:
            end_dim += len(shape)
        
        flattened_shape = shape[:start_dim] + (-1,) + shape[end_dim+1:]
        out_data = self.data.reshape(flattened_shape)
        
        out = Tensor(out_data)
        
        if self.required_grad:
            out._prev = (self,)
            
            def _backward():
                self.grad += out.grad.reshape(self.data.shape)
            
            out._backward = _backward
        
        return out



    # ********** Topological sort and backward **********

    @staticmethod
    def topo(node):
        visited = set()
        order = []

        def dfs(n):

            if id(n) not in visited:
                visited.add(id(n))

                for parent in n._prev:
                    dfs(parent)
                order.append(n)

        dfs(node)
        return order

    def backward(self):
        order = Tensor.topo(self)

        for node in order:
            node.grad = np.zeros_like(node.data)
        self.grad = np.ones_like(self.data)

        for node in reversed(order):
            node._backward()


if __name__=="__main__":
   
    a = Tensor([[1,2,3],[8,9,0]])
    b = Tensor([[5,6,7],[9,7,2]])
    c = a * b
    c.backward()

    print("Forward result c = a * b:\n", c.data)
    print("Gradient of a:\n", a.grad)
    print("Gradient of b:\n", b.grad)
