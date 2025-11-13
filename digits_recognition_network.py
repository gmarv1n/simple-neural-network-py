import os
import numpy as np
from collections import Counter
import urllib.request
from scipy.io import loadmat

class DigitsRecognitionNetwork:
    def __init__(self, input_size, hidden_size, output_size ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        self.W1 = np.random.randn(self.input_size, self.hidden_size) * 0.1
        self.b1 = np.zeros((1, self.hidden_size))
        
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * 0.1
        self.b2 = np.zeros((1, self.output_size))
        
        print(f"Net created. Input: {self.input_size} Hidden: {self.hidden_size} Output: {self.output_size}")
        
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forwardPropagation(self, x):
        self.z1 = np.dot(x, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)
        
        return self.a2
    
    def backwardPropagation(self, X, y, learning_rate):
        self.error = self.a2 - y
        m = X.shape[0]
        
        dZ2 = self.error * self.sigmoid_derivative(self.a2)
        dW2 = np.dot(self.a1.T, dZ2) / m
        db2 = np.sum(dZ2, axis = 0, keepdims=True) / m
        
        dZ1 = np.dot(dZ2, self.W2.T) * self.sigmoid_derivative(self.a1)
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m
        
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        
    def compute_loss(self, y):
        return np.mean((self.a2 - y) ** 2)
    
    def predict(self, X):
        self.forwardPropagation(X)
        
        return np.argmax(self.a2, axis=1)
    
def load_mnist():
    filename = 'data/mnist-original.mat'
   
    if not os.path.exists(filename):
       print("Downloading mnist data...")
       os.makedirs('data', exist_ok=True)
       
       url = 'https://github.com/amplab/datascience-sp14/raw/master/lab7/mldata/mnist-original.mat'
       urllib.request.urlretrieve(url,filename)
       
       print("Data downloaded")
       
    mnist = loadmat(filename)
    
    X = mnist['data'].T
    y = mnist['label'].T
    
    X = X.astype('float32') / 255.0
    y = y.astype('int')
    
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    print(f"Donwloaded {len(X)} real examples of MNIST!")
    return X[:1000], y[:1000]

def one_hot_encode(y, num_classes=10):
    # example: y=3 -> [0 0 0 1 0 0 0 0 0 0]
    return np.eye(num_classes)[y.reshape(-1)]


if __name__ == "__main__":
    X_train, y_train = load_mnist()
    y_train_onehot = one_hot_encode(y_train)
    
    nn = DigitsRecognitionNetwork(784, 128, 10)
    
    learning_epochs = 10000
    batch_size = 100
    
    for epoch in range(learning_epochs):
        batch_indices = np.random.choice(len(X_train), batch_size, replace=False)
        X_batch = X_train[batch_indices]
        y_batch_onehot = y_train_onehot[batch_indices]
        
        nn.forwardPropagation(X_batch)
        
        nn.backwardPropagation(X_batch, y_batch_onehot, learning_rate=0.1)
        
        if epoch % 100 == 0:
            error = nn.compute_loss(y_batch_onehot)
            
            predictions = nn.predict(X_batch)
            true_labels = y_train[batch_indices].flatten()
            accuracy = np.mean(predictions == true_labels) * 100
            print(f"Epoch: {epoch} Error: {error} Accuracy: {accuracy:.1f}%")
            
    print("\nTest")
    test_indices = np.random.choice(len(X_train), 100, replace=False)
    X_test = X_train[test_indices]
    y_test = y_train[test_indices].flatten()
    
    test_predictions = nn.predict(X_test)
    test_accuracy = np.mean(test_predictions == y_test) * 100
    print(f"Accuracy on 100 RANDOM examples: {test_accuracy:.1f}%")
    
    print("\nPrediction examples:")
    for i in range(10):
        print(f"Digit: {y_test[i]} => Prediction: {test_predictions[i]}")  