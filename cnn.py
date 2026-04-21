import numpy as np
from read_MNIST import load_data

# activation + loss fns
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def cross_entropy(y_pred, y_true):
    m = y_true.shape[0]
    return -np.sum(np.log(y_pred[range(m), y_true] + 1e-9)) / m

# cnn model
class CNN:
    def __init__(self, kernel_size=3, lr=0.01):
        self.lr = lr
        self.kernel_size = kernel_size

        self.kernel = np.random.randn(kernel_size, kernel_size) * 0.1

        conv_out = 28 - kernel_size + 1
        self.fc_input_size = conv_out * conv_out

        self.W = np.random.randn(self.fc_input_size, 10) * 0.01
        self.b = np.zeros((1, 10))

    def convolve(self, X):
        batch_size, H, W = X.shape
        k = self.kernel_size
        out_size = H - k + 1

        output = np.zeros((batch_size, out_size, out_size))

        for i in range(out_size):
            for j in range(out_size):
                region = X[:, i:i+k, j:j+k]
                output[:, i, j] = np.sum(region * self.kernel, axis=(1,2))

        return output

    def forward(self, X):
        self.conv_out = self.convolve(X)
        self.relu_out = relu(self.conv_out)

        self.flat = self.relu_out.reshape(X.shape[0], -1)

        self.Z = self.flat @ self.W + self.b
        self.A = softmax(self.Z)

        return self.A

    def backward(self, X, y):
        m = X.shape[0]

        dZ = self.A.copy()
        dZ[range(m), y] -= 1
        dZ /= m

        dW = self.flat.T @ dZ
        db = np.sum(dZ, axis=0, keepdims=True)

        dflat = dZ @ self.W.T
        dconv = dflat.reshape(self.relu_out.shape)
        dconv *= relu_derivative(self.conv_out)

        dkernel = np.zeros_like(self.kernel)
        k = self.kernel_size

        for i in range(k):
            for j in range(k):
                region = X[:, i:i + dconv.shape[1], j:j + dconv.shape[2]]
                dkernel[i, j] = np.sum(region * dconv)

        dkernel /= m

        self.kernel -= self.lr * dkernel
        self.W -= self.lr * dW
        self.b -= self.lr * db

    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

# train + test
def main():
    train_loader, test_loader = load_data()
    model = CNN()

    # TRAIN
    for epoch in range(30):
        total_loss = 0

        for images, labels in train_loader:
            X = images.numpy().squeeze(1)
            y = labels.numpy()

            y_pred = model.forward(X)
            loss = cross_entropy(y_pred, y)
            total_loss += loss

            model.backward(X, y)

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    # test
    correct, total = 0, 0

    for images, labels in test_loader:
        X = images.numpy().squeeze(1)
        y = labels.numpy()

        preds = model.predict(X)
        correct += np.sum(preds == y)
        total += len(y)

    print("Test Accuracy:", correct / total)

# entry point
if __name__ == "__main__":
    main()