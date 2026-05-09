import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score


np.random.seed(0)


def load_data():
    X = np.load(r'D:\Machine Learning Course\ML-Algorithms-From-Scratch\NN Multiclass Classifier\dataset/X.npy')
    y = np.load(r'D:\Machine Learning Course\ML-Algorithms-From-Scratch\NN Multiclass Classifier\dataset/y.npy')

    # Normalize data
    X = X / 255.0

    return X, y


def dtanh(y):   # tanh derivative
    return 1 - y ** 2


def softmax_batch(x):
    X=np.asarray(x)
    x_max=np.max(X,axis=1,keepdims=True) 
    X=X-x_max#to solve overflow problem

    exps=np.exp(X)

    return exps/np.sum(exps,axis=1,keepdims=True)


def cross_entropy_batch(y_true, y_pred):
    shpae_rows=y_true.shape[0]
    log_pred=np.log(y_pred + 1e-9)
    cross_entropy=y_true*log_pred
    return(-1*np.sum(cross_entropy)/shpae_rows)

def forward(X_batch, W1, b1, W2, b2, W3, b3):
    net1 = np.dot(X_batch, W1) + b1
    out1 = np.tanh(net1)       
    net2 = np.dot(out1, W2) + b2
    out2 = np.tanh(net2)       
    net3 = np.dot(out2, W3) + b3      
    out3 = softmax_batch(net3)

    return net1, out1, net2, out2, net3, out3
def backward(X_batch, y_batch, W2, W3, out1, out2, out3):
    dE_dnet3 = out3 - y_batch   # remaining logic is same for even the regression code we did(advantage of using softmax with cross entropy)
    dE_dout2 = np.dot(dE_dnet3 , W3.T)
    dE_dnet2 = dE_dout2 * dtanh(out2)
    dE_dout1 = np.dot(dE_dnet2, W2.T)       
    dE_dnet1 = dE_dout1 * dtanh(out1)

    dW3 = np.dot(out2.T,dE_dnet3) 
    db3 = np.sum(dE_dnet3, axis=0 , keepdims=True)       
    dW2 = np.dot(out1.T,dE_dnet2) 
    db2 = np.sum(dE_dnet2, axis=0 , keepdims=True) 
    dW1 = np.dot(X_batch.T,dE_dnet1)
    db1 = np.sum(dE_dnet1, axis=0 , keepdims=True) 

    return dW1, db1, dW2, db2, dW3, db3, \
           dE_dnet3, dE_dout2, dE_dnet2, dE_dnet1

class NeuralNetworkMultiClassifier:
    def __init__(self, input_dim, hidden_dim1, hidden_dim2, output_dim):
        # initialization
        self.W1 = np.random.randn(input_dim, hidden_dim1)
        self.b1 = np.zeros((1, hidden_dim1))

        self.W2 = np.random.randn(hidden_dim1, hidden_dim2)
        self.b2 = np.zeros((1, hidden_dim2))

        self.W3 = np.random.randn(hidden_dim2, output_dim)
        self.b3 = np.zeros((1, output_dim))

    def train(self, X_train, y_train, X_test, y_test,
              learning_rate=1e-2, n_epochs=20, batch_size=32):

        m, n = X_train.shape
        loss_history = []
        accuracy_history = []

        for epoch in range(n_epochs):

            epoch_loss = 0
            num_batches = 0

            for i in range(0, m, batch_size):
                X_batch = X_train[i:i + batch_size]
                y_batch = y_train[i:i + batch_size]

                # forward
                net1, out1, net2, out2, net3, out3 = forward(
                    X_batch,
                    self.W1, self.b1,
                    self.W2, self.b2,
                    self.W3, self.b3
                )

                y_pred_batch = out3

                # loss (batch)
                loss = cross_entropy_batch(
                    y_true=y_batch,
                    y_pred=y_pred_batch
                )

                epoch_loss += loss
                num_batches += 1

                # backprop
                dW1, db1, dW2, db2, dW3, db3, _, _, _, _ = backward(
                    X_batch,
                    y_batch,
                    self.W2,
                    self.W3,
                    out1,
                    out2,
                    out3
                )

                # update
                self.W1 -= learning_rate * dW1
                self.b1 -= learning_rate * db1
                self.W2 -= learning_rate * dW2
                self.b2 -= learning_rate * db2
                self.W3 -= learning_rate * dW3
                self.b3 -= learning_rate * db3

            #average loss per epoch
            epoch_loss /= num_batches
            loss_history.append(epoch_loss)

            # accuracy on test set
            acc = self.test(forward, X_test, y_test)
            accuracy_history.append(acc)

            print(f"Epoch {epoch+1}, Loss: {epoch_loss:.4f}, Accuracy: {acc:.4f}")

        return loss_history, accuracy_history

    def test(self, forward, X_test, y_test):
        y_pred = forward(
            X_test,
            self.W1, self.b1,
            self.W2, self.b2,
            self.W3, self.b3
        )[-1]

        y_pred = np.argmax(y_pred, axis=1)
        y_true = np.argmax(y_test, axis=1)

        return accuracy_score(y_true, y_pred)


if __name__ == '__main__':
    X, y = load_data()
    encoder = OneHotEncoder(sparse_output=False)
    y_onehot = encoder.fit_transform(y.reshape(-1, 1))

    X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42,shuffle=True)

    nn = NeuralNetworkMultiClassifier(X_train.shape[1], 20, 15, 10)

    nn.train(X_train, y_train, X_test, y_test)
