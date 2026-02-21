# pylint: disable=redefined-outer-name, attribute-defined-outside-init, too-many-locals, too-many-arguments, too-many-instance-attributes, line-too-long, invalid-name, unsubscriptable-object, unused-argument
"""
Implementation of a neural network from scratch using NumPy.
Includes fully connected (linear) layers, activation functions,
and convolutional layers with forward and backward passes.
Designed for educational purposes and simple experimentation.
"""

import numpy as np
from sklearn.metrics import accuracy_score, classification_report


class Layer:
    """Base class for all layers in the neural network."""

    def forward(self, inputs):
        """Compute the forward pass of the layer.

        Args:
            inputs (np.ndarray): Input data.

        Returns:
            np.ndarray: Output of the layer.
        """
        raise NotImplementedError

    def __call__(self, inputs):
        return self.forward(inputs)


class LinearLayer:
    """Fully connected linear layer performing affine transformation."""

    def __init__(self, input_size, output_size, weights=None, bias=None):
        """Initialize weights and biases.

        Args:
            input_size (int): Number of input features.
            output_size (int): Number of output features.
            weights (np.ndarray, optional): Weight matrix.
            bias (np.ndarray, optional): Bias vector.
        """
        if weights is None:
            weights = np.random.randn(output_size, input_size) * 0.01
        if bias is None:
            bias = np.zeros(output_size)
        self.weights = weights
        self.bias = bias

    def forward(self, inputs):
        """Compute the forward pass.

        Args:
            inputs (np.ndarray): Input data of shape (batch_size, input_size).

        Returns:
            np.ndarray: Output data of shape (batch_size, output_size).
        """
        self.inputs = inputs  # Save input for backward pass
        return np.dot(inputs, self.weights.T) + self.bias

    def backward(self, grad_output, lr):
        """Compute gradients and update parameters using gradient descent.

        Args:
            grad_output (np.ndarray): Gradient of loss w.r.t. output.
            lr (float): Learning rate.

        Returns:
            np.ndarray: Gradient of loss w.r.t. input.
        """
        grad_weights = np.dot(grad_output.T,
                              self.inputs)  # Gradient w.r.t weights
        grad_bias = np.sum(grad_output, axis=0)  # Gradient w.r.t biases
        grad_input = np.dot(grad_output, self.weights)  # Gradient w.r.t input
        self.weights -= lr * grad_weights
        self.bias -= lr * grad_bias
        return grad_input

    def __call__(self, inputs):
        return self.forward(inputs)

    def num_params(self):
        """Return total number of parameters in the layer."""
        return self.weights.size + self.bias.size


class ReLU:
    """ReLU activation function."""

    def forward(self, inputs):
        """Apply ReLU activation.

        Args:
            inputs (np.ndarray): Input data.

        Returns:
            np.ndarray: Activated output.
        """
        self.inputs = inputs  # Save input for backward pass
        return np.maximum(0, inputs)

    def backward(self, grad_output, lr):
        """Compute gradient of ReLU w.r.t input.

        Args:
            grad_output (np.ndarray): Gradient of loss w.r.t. output.
            lr (float): Learning rate (unused here).

        Returns:
            np.ndarray: Gradient of loss w.r.t. input.
        """
        return grad_output * (self.inputs > 0)

    def __call__(self, inputs):
        return self.forward(inputs)

    def num_params(self):
        """ReLU has no parameters."""
        return 0


class Sigmoid:
    """Sigmoid activation function."""

    def forward(self, inputs):
        """Apply sigmoid activation.

        Args:
            inputs (np.ndarray): Input data.

        Returns:
            np.ndarray: Activated output.
        """
        self.inputs = inputs  # Save input for backward pass
        return 1 / (1 + np.exp(-inputs))

    def backward(self, grad_output, lr):
        """Compute gradient of sigmoid w.r.t input.

        Args:
            grad_output (np.ndarray): Gradient of loss w.r.t. output.
            lr (float): Learning rate (unused here).

        Returns:
            np.ndarray: Gradient of loss w.r.t. input.
        """
        s = 1 / (1 + np.exp(-self.inputs))
        return grad_output * s * (1 - s)

    def __call__(self, inputs):
        return self.forward(inputs)

    def num_params(self):
        """Sigmoid has no parameters."""
        return 0


class Softmax:
    """Softmax activation function for multi-class classification."""

    def forward(self, inputs):
        """Apply softmax activation.

        Args:
            inputs (np.ndarray): Input data.

        Returns:
            np.ndarray: Softmax probabilities.
        """
        self.inputs = inputs  # Save input for backward pass (not used here)
        exp_shifted = np.exp(inputs - np.max(inputs, axis=-1, keepdims=True))
        return exp_shifted / np.sum(exp_shifted, axis=-1, keepdims=True)

    def backward(self, grad_output, lr):
        """Backward pass for softmax (identity here, usually combined with loss).

        Args:
            grad_output (np.ndarray): Gradient of loss w.r.t. output.
            lr (float): Learning rate (unused here).

        Returns:
            np.ndarray: Gradient of loss w.r.t. input.
        """
        return grad_output

    def __call__(self, inputs):
        return self.forward(inputs)

    def num_params(self):
        """Softmax has no parameters."""
        return 0


class NeuralNetwork:
    """Neural network composed of multiple layers."""

    def __init__(self, layers):
        """Initialize with a list of layers.

        Args:
            layers (list): List of layer instances.
        """
        self.layers = layers

    def __call__(self, inputs):
        return self.forward(inputs)

    def forward(self, inputs):
        """Forward pass through all layers.

        Args:
            inputs (np.ndarray): Input data.

        Returns:
            np.ndarray: Network output.
        """
        output = inputs
        for layer in self.layers:
            output = layer(output)
        return output

    def backward(self, grad_output, lr):
        """Backward pass through all layers in reverse order.

        Args:
            grad_output (np.ndarray): Gradient of loss w.r.t. output.
            lr (float): Learning rate.
        """
        for layer in reversed(self.layers):
            if hasattr(layer, "backward"):
                grad_output = layer.backward(grad_output, lr)

    def train_batch(self, inputs, targets, lr):
        """Train the network on a batch of data.

        Args:
            inputs (np.ndarray): Input batch data.
            targets (np.ndarray): True labels for the batch.
            lr (float): Learning rate.

        Returns:
            float: Cross-entropy loss for the batch.
        """
        predictions = self.forward(inputs)
        loss = cross_entropy_loss(predictions, targets)
        grad = cross_entropy_grad(predictions, targets)
        self.backward(grad, lr)
        return loss

    def num_params(self):
        """Return total number of parameters in the network."""
        num = 0
        for layer in self.layers:
            num += layer.num_params()
        return num


class SimpleConv:
    """Быстрая реализация 2D свёртки с backward на NumPy без циклов."""

    def __init__(self, kernel_size=3, kernel=None):
        if kernel is not None:
            self.kernel = np.array(kernel, dtype=float)
        elif isinstance(kernel_size, int):
            self.kernel = np.random.randn(kernel_size, kernel_size) * 0.1
        else:
            raise TypeError("kernel_size должен быть целым числом, если kernel не задан")

    def forward(self, inputs):
        """Прямой проход: создаём матрицу окон и применяем tensordot."""
        self.inputs = inputs
        h, w = inputs.shape
        kh, kw = self.kernel.shape
        oh, ow = h - kh + 1, w - kw + 1

        from numpy.lib.stride_tricks import as_strided
        shape = (oh, ow, kh, kw)
        strides = inputs.strides * 2
        self.windows = as_strided(inputs, shape=shape, strides=strides)

        output = np.tensordot(self.windows, self.kernel, axes=([2, 3], [0, 1]))
        return output

    def backward(self, grad_output, lr):
        """Обратный проход через tensordot — без циклов."""
        kh, kw = self.kernel.shape

        # dL/dK = sum по всем окнам (градиент × входное окно)
        grad_kernel = np.tensordot(self.windows, grad_output, axes=([0, 1], [0, 1]))

        # dL/dX — это "обратная свёртка" градиента с ядром
        grad_input = np.zeros_like(self.inputs)
        padded_grad = np.pad(
            grad_output,
            ((kh - 1, kh - 1), (kw - 1, kw - 1)),
            mode='constant'
        )

        from numpy.lib.stride_tricks import as_strided
        shape = grad_input.shape + self.kernel.shape
        strides = padded_grad.strides * 2
        grad_windows = as_strided(padded_grad, shape=shape, strides=strides)

        # Используем перевёрнутое ядро
        grad_input = np.tensordot(grad_windows, self.kernel[::-1, ::-1], axes=([2, 3], [0, 1]))

        # Обновляем ядро
        self.kernel -= lr * grad_kernel
        return grad_input

    def __call__(self, inputs):
        return self.forward(inputs)

    def num_params(self):
        return self.kernel.size




def cross_entropy_loss(predictions, true_labels):
    """Compute cross-entropy loss for multi-class classification.

    Args:
        predictions (np.ndarray): Predicted probabilities, shape (m, num_classes).
        true_labels (np.ndarray): True class indices, shape (m,).

    Returns:
        float: Average cross-entropy loss.
    """
    eps = 1e-12
    predictions = np.clip(predictions, eps, 1 - eps)
    m = true_labels.shape[0]
    return -np.sum(np.log(predictions[np.arange(m), true_labels])) / m


def cross_entropy_grad(predictions, true_labels):
    """Compute gradient of cross-entropy loss w.r.t. predictions.

    Args:
        predictions (np.ndarray): Predicted probabilities, shape (m, num_classes).
        true_labels (np.ndarray): True class indices, shape (m,).

    Returns:
        np.ndarray: Gradient of loss w.r.t. predictions.
    """
    m = true_labels.shape[0]
    grad = predictions.copy()
    grad[np.arange(m), true_labels] -= 1
    grad /= m
    return grad


def load_mnist(path):
    """Load MNIST dataset from .npz file and normalize images.

    Args:
        path (str): Path to MNIST .npz file.

    Returns:
        tuple: (inputs_train, targets_train, inputs_test, targets_test)
    """
    data = np.load(path)
    inputs_train, targets_train = data["x_train"], data["y_train"]
    inputs_test, targets_test = data["x_test"], data["y_test"]
    inputs_train = inputs_train.reshape(len(inputs_train), -1) / \
        255.0  # Flatten and normalize
    inputs_test = inputs_test.reshape(len(inputs_test), -1) / 255.0
    return inputs_train, targets_train, inputs_test, targets_test


if __name__ == "__main__":
    # --- Загрузка и подготовка данных MNIST ---
    path = "/Users/georgijtadziev/Documents/proga/ml/seminar/mnist.npz"
    inputs_train, targets_train, inputs_test, targets_test = load_mnist(path)

    # Преобразуем входы для свёрточного слоя: (batch, 1, 28, 28)
    inputs_train = inputs_train.reshape(-1, 1, 28, 28)
    inputs_test = inputs_test.reshape(-1, 1, 28, 28)

    # --- Определение слоя Flatten ---
    class Flatten:
        """Layer to flatten multi-dimensional input into 2D array."""
        def forward(self, inputs):
            self.shape = inputs.shape  # Save original shape
            return inputs.reshape(inputs.shape[0], -1)
        def backward(self, grad_output, lr):
            return grad_output.reshape(self.shape)
        def __call__(self, inputs):
            return self.forward(inputs)
        def num_params(self):
            return 0

    # --- Простая сеть с SimpleConvBatch ---
    class SimpleConvBatch:
        """
        Обёртка над SimpleConv для пакетной обработки (один и тот же набор ядер для каждого изображения).
        """
        def __init__(self, kernel_size=3, out_channels=8):
            self.out_channels = out_channels
            self.convs = [SimpleConv(kernel_size) for _ in range(out_channels)]
        def forward(self, inputs):
            # inputs: (batch, 1, H, W)
            batch, ch, h, w = inputs.shape
            outputs = []
            for conv in self.convs:
                out = np.array([conv(inputs[i,0]) for i in range(batch)])  # (batch, h', w')
                outputs.append(out)
            outputs = np.stack(outputs, axis=1)  # (batch, out_channels, h', w')
            self.inputs = inputs
            self.last_outputs = outputs
            return outputs
        def backward(self, grad_output, lr):
            # grad_output: (batch, out_channels, h', w')
            batch, out_ch, h_p, w_p = grad_output.shape
            grad_input = np.zeros_like(self.inputs)
            for idx, conv in enumerate(self.convs):
                for i in range(batch):
                    grad_input[i,0] += conv.backward(grad_output[i, idx], lr)
            return grad_input
        def __call__(self, inputs):
            return self.forward(inputs)
        def num_params(self):
            return sum(conv.num_params() for conv in self.convs)

    simpleconv = SimpleConvBatch(kernel_size=3, out_channels=8)
    net_simple = NeuralNetwork(
        [
            simpleconv,
            ReLU(),
            Flatten(),
            LinearLayer(8 * 26 * 26, 128),  # 28-3+1=26
            ReLU(),
            LinearLayer(128, 64),
            ReLU(),
            LinearLayer(64, 10),
            Softmax(),
        ]
    )

    epochs = 20
    lr = 0.025
    batch_size = 4
    import sys

    print("\n=== Обучение простой сверточной сети (SimpleConvBatch) на MNIST ===")
    nets = [("SimpleConv", net_simple)]
    train_loss_histories = []
    test_accuracies = []

    for net_name, net_model in nets:
        print(f"\n--- Обучение сети с {net_name} ---")
        losses_history = []
        for epoch in range(epochs):
            indices = np.arange(len(inputs_train))
            np.random.shuffle(indices)
            _inputs_train = inputs_train[indices]
            _targets_train = targets_train[indices]
            losses = []
            for i in range(0, len(_inputs_train), batch_size):
                inputs_batch = _inputs_train[i: i + batch_size]
                targets_batch = _targets_train[i: i + batch_size]
                loss = net_model.train_batch(inputs_batch, targets_batch, lr)
                losses.append(loss)
                progress = (i + batch_size) / len(_inputs_train)
                bar_len = 30
                filled = int(bar_len * progress)
                bar = "█" * filled + "-" * (bar_len - filled)
                sys.stdout.write(
                    f"\r{net_name} | Эпоха {epoch + 1}/{epochs} |{bar}| {progress * 100:5.1f}%  loss={loss:.4f}"
                )
            sys.stdout.flush()
            avg_loss = np.mean(losses)
            losses_history.append(avg_loss)
            print(f"\n{net_name} | Эпоха {epoch + 1}/{epochs} завершена, средний loss = {avg_loss:.4f}")
        train_loss_histories.append(losses_history)
        # Test accuracy
        test_preds = np.argmax(net_model.forward(inputs_test), axis=1)
        acc = accuracy_score(targets_test, test_preds)
        test_accuracies.append(acc)
        print(f"\n{net_name} | Точность на тесте: {acc:.4f}")
        print(
            f"\n{net_name} | Отчёт классификации:\n",
            classification_report(targets_test, test_preds))

    # --- Вывод результатов ---
    print("\n=== Динамика обучения (loss по эпохам) ===")
    for net_name, losses in zip(["SimpleConv"], train_loss_histories):
        print(f"{net_name}: losses per epoch: {['%.4f' % l for l in losses]}")
    print("\n=== Точность на тесте ===")
    for net_name, acc in zip(["SimpleConv"], test_accuracies):
        print(f"{net_name}: test accuracy = {acc:.4f}")