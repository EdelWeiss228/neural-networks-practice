import numpy as np

SEED = 42
np.random.seed(SEED)

class Layer():
    def __init__(self,):
        pass
    def forward(self, x):
        pass
    def __call__(self, x):
        return self.forward(x)
    
    def backward(self, x, grad_L):
        return [self.grad_x(x, grad_L), self.grad_params(x, grad_L)]
    
    def grad_x(self, x, grad_L):
        raise NotImplementedError
    
    def grad_params(self, x, grad_L):
        raise NotImplementedError

    
class CrossEntropy:
    def __init__(self, eps=1e-9):
        self.eps = eps

    def forward(self, logits, labels):
        exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        self.probs = probs
        self.labels = labels
        return -np.mean(np.sum(labels * np.log(probs + self.eps), axis=1))

    def __call__(self, logits, labels):
        return self.forward(logits, labels)

    def grad_x(self, logits, labels):
        return (self.probs - labels) / labels.shape[0]

    def num_params(self):
        return 0

class NeuralNetwork:
    def __init__(self, layers, loss):
        self.layers = layers
        self.loss = loss
    
    def fit(self, X, Y, batch_size, n_epochs, learning_rate):
        for epoch in range(n_epochs):
            self.fit_one_epoch(X, Y, batch_size, learning_rate)
    
    def fit_one_epoch(self, X, Y, batch_size, learning_rate):
        batch_num = len(X) // batch_size
        for i in range(batch_num - 1):
            X_batch = X[i*batch_size: (i+1)*batch_size] 
            Y_batch = Y[i*batch_size: (i+1)*batch_size]
            self.train_one_step(X_batch, Y_batch, learning_rate)
    
    def grad_x(self, x, y):
        activations = [x]
        for layer in self.layers:
            x = layer(x)
            activations.append(x)
        self.loss.forward(activations[-1], y)
        grad = self.loss.grad_x(activations[-1], y)
        for i in reversed(range(len(self.layers))):
            grad = self.layers[i].grad_x(activations[i], grad)
        return grad
    
    def train_one_step(self, X_batch, Y_batch, learning_rate):
        activations = [X_batch]
        for layer in self.layers:
            X_batch = layer(X_batch)
            activations.append(X_batch)

        if Y_batch.ndim == 1:
            Y_batch = np.eye(activations[-1].shape[1])[Y_batch]

        self.loss.forward(activations[-1], Y_batch)

        grad = self.loss.grad_x(activations[-1], Y_batch)

        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            x = activations[i]
            grad_x = layer.grad_x(x, grad)
            if hasattr(layer, 'grad_params'):
                grad_w, grad_b = layer.grad_params(x, grad)
                if hasattr(layer, 'W'):
                    layer.W -= learning_rate * grad_w
                if hasattr(layer, 'b'):
                    layer.b -= learning_rate * grad_b
            grad = grad_x
    
    def __call__(self, x):
        return self.forward(x)
    
    def forward(self, x, y=None):
        output = x
        for layer in self.layers:
            output = layer(output) 
        if y is not None:
            return self.loss(output, y)
        else:
            return output
    
    def num_params(self):
        num = 0
        for layer in self.layers:
            num += layer.num_params()
        return num
        

class LinearLayer():
    def __init__(self, input_size, output_size, W=None, b=None):
        if W is None:
            W = np.random.randn(input_size, output_size) * 0.01
        if b is None:
            b = np.zeros(output_size)
        self.W = W
        self.b = b
        
    def forward(self, x):
        return x @ self.W + self.b 
    
    def __call__(self, x):
        return self.forward(x)

    def grad_x(self, x, grad_L):
        return grad_L @ self.W.T
    
    def grad_params(self, x, grad_L):
        grad_W = x.T @ grad_L
        grad_b = np.sum(grad_L, axis=0)
        return grad_W, grad_b

    def num_params(self):
        return self.W.size + self.b.size
        
        
class ReLU():
    def forward(self, x):
        return np.maximum(0, x)
    
    def __call__(self, x):
        return self.forward(x)
    
    def grad_x(self, x, grad_L):
        return grad_L * (x > 0)
    
    def num_params(self):
        return 0
    
    def grad_params(self, x, grad_L):
        return None, None
    
class Sigmoid():
    def forward(self, x):
        return 1 / (1 + np.exp(-x))
    
    def __call__(self, x):
        return self.forward(x)
    
    def grad_x(self, x, grad_L):
        sig = self.forward(x)
        return grad_L * sig * (1 - sig)
    
    def num_params(self):
        return 0
    
    def grad_params(self, x, grad_L):
        return None, None
    
class Softmax():
    def forward(self, x):
        e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e_x / np.sum(e_x, axis=1, keepdims=True)
    
    def __call__(self, x):
        return self.forward(x)
    
    def grad_x(self, x, grad_L):
        S = self.forward(x)
        return S * (grad_L - np.sum(grad_L * S, axis=1, keepdims=True))
    
    def num_params(self):
        return 0
    
    def grad_params(self, x, grad_L):
        return None, None
    
class SimpleConv:
    def __init__(self, kernel_size=3, kernel=None):
        self.kernel_size = kernel_size
        if kernel is None:
            self.kernel = np.random.randn(kernel_size, kernel_size) * 0.01
        else:
            self.kernel = kernel.astype(np.float64)

    def forward(self, x):
        x = x.astype(np.float64)
        batch_size, height, width = x.shape
        k = self.kernel_size
        out_h, out_w = height - k + 1, width - k + 1
        out = np.zeros((batch_size, out_h, out_w), dtype=np.float64)
        for i in range(out_h):
            for j in range(out_w):
                region = x[:, i:i+k, j:j+k]
                out[:, i, j] = np.tensordot(region, self.kernel, axes=([1,2],[0,1]))
        return out

    def __call__(self, x):
        return self.forward(x)

    def grad_x(self, x, grad_L):
        x = x.astype(np.float64)
        kernel = self.kernel.astype(np.float64)
        batch_size, height, width = x.shape
        k = self.kernel_size
        grad_input = np.zeros_like(x, dtype=np.float64)

        for i in range(k):
            for j in range(k):
                grad_input[:, i:i+grad_L.shape[1], j:j+grad_L.shape[2]] += grad_L * kernel[i, j]
        return grad_input

    def num_params(self):
        return self.kernel.size

from numpy.lib.stride_tricks import as_strided

class Conv:
    def __init__(self, kernel_size, padding, stride, input_channels, output_channels):
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.W = np.random.randn(output_channels, input_channels, kernel_size, kernel_size) * 0.01
        self.b = np.zeros(output_channels)
    
    def forward(self, x):
        batch_size, in_c, in_h, in_w = x.shape
        k = self.kernel_size
        p = self.padding
        s = self.stride

        x_padded = np.pad(x, ((0,0),(0,0),(p,p),(p,p)), mode='constant')

        out_h = (in_h + 2*p - k)//s + 1
        out_w = (in_w + 2*p - k)//s + 1

        shape = (batch_size, in_c, out_h, out_w, k, k)
        strides = (
            x_padded.strides[0],
            x_padded.strides[1],
            s * x_padded.strides[2],
            s * x_padded.strides[3],
            x_padded.strides[2],
            x_padded.strides[3]
        )
        x_strided = as_strided(x_padded, shape=shape, strides=strides)

        out = np.tensordot(x_strided, self.W, axes=([1,4,5],[1,2,3]))  
        out = np.moveaxis(out, -1, 1)  

        out += self.b[None, :, None, None]
        return out

    def __call__(self, x):
        return self.forward(x)

    def grad_x(self, x, grad_L):
        batch_size, in_c, in_h, in_w = x.shape
        k = self.kernel_size
        p = self.padding
        s = self.stride

        x_padded = np.pad(x, ((0,0),(0,0),(p,p),(p,p)), mode='constant')
        grad_input_padded = np.zeros_like(x_padded)

        out_h = (in_h + 2*p - k)//s + 1
        out_w = (in_w + 2*p - k)//s + 1

        shape = (batch_size, in_c, out_h, out_w, k, k)
        strides = (
            grad_input_padded.strides[0],
            grad_input_padded.strides[1],
            s * grad_input_padded.strides[2],
            s * grad_input_padded.strides[3],
            grad_input_padded.strides[2],
            grad_input_padded.strides[3]
        )
        grad_input_strided = as_strided(grad_input_padded, shape=shape, strides=strides)

        for oc in range(self.output_channels):
            grad_input_strided += grad_L[:, oc, :, :][:, None, :, :, None, None] * self.W[oc][None, :, None, None, :, :]

        if p > 0:
            return grad_input_padded[:, :, p:-p, p:-p]
        else:
            return grad_input_padded

    def grad_params(self, x, grad_L):
        batch_size, in_c, in_h, in_w = x.shape
        k = self.kernel_size
        p = self.padding
        s = self.stride

        x_padded = np.pad(x, ((0,0),(0,0),(p,p),(p,p)), mode='constant')

        out_h = (in_h + 2*p - k)//s + 1
        out_w = (in_w + 2*p - k)//s + 1

        grad_W = np.zeros_like(self.W)
        grad_b = np.zeros_like(self.b)

        shape = (batch_size, in_c, out_h, out_w, k, k)
        strides = (
            x_padded.strides[0],
            x_padded.strides[1],
            s * x_padded.strides[2],
            s * x_padded.strides[3],
            x_padded.strides[2],
            x_padded.strides[3]
        )
        x_strided = as_strided(x_padded, shape=shape, strides=strides)

        for oc in range(self.output_channels):
            grad_W[oc] = np.tensordot(grad_L[:, oc, :, :], x_strided, axes=([0,1,2],[0,2,3]))
            grad_b[oc] = np.sum(grad_L[:, oc, :, :])

        return grad_W, grad_b

    def num_params(self):
        return self.W.size + self.b.size

class Flatten():
    def forward(self, x):
        return x.reshape(x.shape[0], -1)
    
    def __call__(self, x):
        return self.forward(x)
    
    def grad_x(self, x, grad_L):
        return grad_L.reshape(x.shape)
    
    def num_params(self):
        return 0
    
    def grad_params(self, x, grad_L):
        return None, None
        
cross_entropy = CrossEntropy(eps=1e-8)

layers = [
    SimpleConv(kernel_size=3),
    ReLU(),
    Flatten(),
    LinearLayer(26*26, 10)
]

neural_network = NeuralNetwork(layers=layers, loss=cross_entropy)

def approximate_grad(model, x, y, eps=1e-5):
    grad_approx = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=[["readwrite"]])
    while not it.finished:
        idx = it.multi_index
        old_val = x[idx]
        x[idx] = old_val + eps
        fx_plus = model.forward(x, y)
        x[idx] = old_val - eps
        fx_minus = model.forward(x, y)
        x[idx] = old_val
        grad_approx[idx] = (fx_plus - fx_minus) / (2 * eps)
        it.iternext()
    return grad_approx

x = np.random.randn(5, 28, 28)
y = np.eye(10)[np.random.choice(10, 5)]

assert np.allclose(neural_network.grad_x(x, y), approximate_grad(neural_network, x, y), atol=1e-4)

neural_network = NeuralNetwork(layers=[ReLU()], loss=cross_entropy)
x_flat = np.random.randn(5, 10)
y_flat = np.eye(10)[np.random.choice(10, 5)]
assert np.allclose(neural_network.grad_x(x_flat, y_flat), approximate_grad(neural_network, x_flat, y_flat), atol=1e-4)

neural_network = NeuralNetwork(layers=[LinearLayer(10,10), ReLU()], loss=cross_entropy)
assert np.allclose(neural_network.grad_x(x_flat, y_flat), approximate_grad(neural_network, x_flat, y_flat), atol=1e-4)

neural_network = NeuralNetwork(layers=[LinearLayer(10,10), ReLU(), LinearLayer(10,10), ReLU()], loss=cross_entropy)
assert np.allclose(neural_network.grad_x(x_flat, y_flat), approximate_grad(neural_network, x_flat, y_flat), atol=1e-4)

neural_network = NeuralNetwork(layers=[LinearLayer(784, 392),
                                       LinearLayer(392, 196),
                                       LinearLayer(196, 98),
                                       LinearLayer(98, 49),
                                       LinearLayer(49, 10),], 
                                       loss=cross_entropy)

neural_network.num_params()

x = np.random.rand(784)
y = neural_network(x)

print(y.shape)

x = np.random.rand(32, 784)
y = neural_network(x)

import numpy as np
import matplotlib.pyplot as plt


def load_data(path='/Users/georgijtadziev/Documents/proga/ml/seminar/mnist.npz'): 
    with np.load(path, allow_pickle=True) as f:
        x_train, y_train = f['x_train'], f['y_train']
        x_test, y_test = f['x_test'], f['y_test']

    return (x_train, y_train), (x_test, y_test)

(x_train, y_train), (x_test, y_test) = load_data(path='/Users/georgijtadziev/Documents/proga/ml/seminar/mnist.npz')
print(x_train.shape, y_train.shape)

# index = 19

# print('label is %d' % y_train[index])
# plt.imshow(x_train[index])
# plt.show()

x_train = x_train.reshape((60000, 28, 28)).astype(np.float64)
x_test = x_test.reshape((10000, 28, 28)).astype(np.float64)


x_train = x_train[:, None, :, :]
x_test = x_test[:, None, :, :]    

print(x_train.shape, x_test.shape)

from sklearn.metrics import accuracy_score

def calculate_accuracy(net, x_test, y_test):
    predictions = []
    batch_size = 32
    for i in range(0, len(x_test), batch_size):
        batch = x_test[i:i+batch_size]
        outputs = net(batch)
        preds = np.argmax(outputs, axis=1)
        predictions.extend(preds)
    predictions = np.array(predictions)
    return accuracy_score(y_test[:len(predictions)], predictions)

layers = [
    Conv(kernel_size=3, padding=0, stride=1, input_channels=1, output_channels=8),
    ReLU(),
    Conv(kernel_size=3, padding=0, stride=1, input_channels=8, output_channels=16),
    ReLU(),
    Flatten(),
    LinearLayer(16*24*24, 128),
    ReLU(),
    LinearLayer(128, 10),
    Softmax(),
]

net = NeuralNetwork(layers, loss=CrossEntropy(eps=1e-8))


for i in range(15):
    net.fit_one_epoch(X=x_train, Y=y_train, batch_size=32, learning_rate=0.001)
    
    accuracy = calculate_accuracy(net, x_test, y_test)
    print(accuracy)