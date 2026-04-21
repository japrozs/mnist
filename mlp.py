import numpy as np
from read_MNIST import load_data

# activation + loss fns
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def cross_entropy(y_pred, y_true):
    m = y_true.shape[0]
    return -np.sum(np.log(y_pred[range(m), y_true] + 1e-9)) / m

# mlp model
class MLP:
    def __init__(self, input_size=784, hidden_size=128, output_size=10, lr=0.01):
        self.lr = lr

        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = sigmoid(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = softmax(self.Z2)

        return self.A2

    def backward(self, X, y):
        m = X.shape[0]

        dZ2 = self.A2.copy()
        dZ2[range(m), y] -= 1
        dZ2 /= m

        dW2 = self.A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * sigmoid_derivative(self.Z1)

        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

# train + test
def main():
    train_loader, test_loader = load_data()
    model = MLP()

    # train
    for epoch in range(30):
        total_loss = 0

        for images, labels in train_loader:
            X = images.numpy().reshape(images.shape[0], -1)
            y = labels.numpy()

            y_pred = model.forward(X)
            loss = cross_entropy(y_pred, y)
            total_loss += loss

            model.backward(X, y)

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    # test
    correct, total = 0, 0

    for images, labels in test_loader:
        X = images.numpy().reshape(images.shape[0], -1)
        y = labels.numpy()

        preds = model.predict(X)
        correct += np.sum(preds == y)
        total += len(y)

    print("Test Accuracy:", correct / total)

# entry point
if __name__ == "__main__":
    main()