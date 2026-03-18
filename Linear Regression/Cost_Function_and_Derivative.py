import numpy as np
from typing import List


def cost_f(X, t, weights):
    m=X.shape[0]
    y_pred=np.dot(X,weights)
    error=y_pred-t
    print(y_pred)
    print(error)
    cost=np.sum(error ** 2) / (2 * m)
    return cost
    

    


def cost_f_derivative(X, t, weights):
    m=X.shape[0]
    y_pred=np.dot(X,weights)
    error=y_pred-t
    cost_derivative= np.dot(error,X)/ (m)
    return cost_derivative


if __name__ == '__main__':
    # Input is 1D feature, e.g. the price
    X = np.array([0, 0.2, 0.4, 0.8, 1.0])
    t = 5 + X   # Output linear, no noise

    X = X.reshape((-1, 1))  # let's reshape in 2D
    X = np.hstack([np.ones((X.shape[0], 1)), X])    # add 1 for c

    print(X.shape)  # 5 x 2: for line mx+c

    weights = np.array([1.0, 1.0])  # starting params

    print(cost_f(X, t, weights)) # cost: 8

    print(cost_f_derivative(X, t, weights))  # dervative: [-4.   -1.92]


    