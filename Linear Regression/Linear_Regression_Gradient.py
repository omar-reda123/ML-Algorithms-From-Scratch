import numpy as np
import pandas as pd
from numpy.linalg import norm
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# Linear Regression cost function
def cost_f(X, t, weights):
    m = X.shape[0]
    y_pred = np.dot(X, weights)
    error = y_pred - t
    cost = np.sum(error ** 2) / (2 * m)
    return cost

# Derivative of the cost function
def cost_f_derivative(X, t, weights):
    m = X.shape[0]
    y_pred = np.dot(X, weights)
    error = y_pred - t
    cost_derivative = np.dot(X.T, error) / m
    return cost_derivative

#Gradient Descent algorithm function 
def Gradient_Descent_ND_Linear_Gradient(X, t, learning_rate=0.001, precision=0.0001, epochs=1000):
    # Add bias column
    X = np.hstack([np.ones((X.shape[0], 1)), X])
    m, n = X.shape


    #initialization
    weights_array = np.zeros((n, 1))
    previous_array = np.full_like(weights_array, np.inf)

    cost_history = []  # ✅ store cost at each iteration
    iters = 0

    #loop
    while norm(weights_array - previous_array) > precision and iters < epochs:
        previous_array = weights_array.copy() #.copy() is a must not to dervivative again
        grad_array = cost_f_derivative(X, t, weights_array)
        weights_array -= learning_rate * grad_array
        iters += 1
        current_cost = cost_f(X, t, weights_array)
        cost_history.append(current_cost)

        if iters % 100 == 0 or iters == 1:
            current_cost = cost_f(X, t, weights_array)
            print(f"Iteration {iters} | Cost: {current_cost:.6f}")

    print(f"\nConverged after {iters} iterations with final cost = {cost_f(X, t, weights_array):.6f}")
    return weights_array,cost_history

# Main section
if __name__ == '__main__':
    df = pd.read_csv(r'D:\Machine Learning Course\Linear Regression\Linear Regression Homework\dataset_200x4_regression.csv')
    Y = df[['Target']]
    X = df.drop(columns='Target')

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    features = np.array(X_scaled)
    target = np.array(Y).reshape(-1, 1)

    weights, cost_history = Gradient_Descent_ND_Linear_Gradient(features, target, learning_rate=0.01, precision=1e-6, max_iterations=10000)

    print("\nFinal weights:\n", weights)


    # =======================
    # ✅ Visualization
    # =======================
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(cost_history) + 1), cost_history, 'b-', linewidth=2)
    plt.title('Cost Function vs Iterations')
    plt.xlabel('Iteration')
    plt.ylabel('Cost (MSE)')
    plt.grid(True)
    plt.show()


#What if we didn't standrize the data?
# Imagine you have:

# Feature 1 (x₁) = house size (in square meters) → ranges around 0–200

# Feature 2 (x₂) = number of rooms → ranges around 1–5

# When computing the gradient:

# 𝑦
# =
# 𝑤0+𝑤1𝑥1+𝑤2𝑥2
# y=w0+w1x1+w2x2

# x₁ values are much larger, so w₁ * x₁ dominates.
# That means the algorithm updates w₁ more aggressively than w₂, even if both are equally important — making training imbalanced and unstable.

# Without Scaling	With Scaling
# 🌀 Long, zig-zag descent	🎯 Smooth, direct descent


# Aspect	MinMaxScaler	StandardScaler
# Output range	[0, 1] (or custom)	Mean 0, Std 1
# Sensitive to outliers?	✅ Yes	❌ Less sensitive
# Typical use	When data is bounded or positive	When data has varying units or outliers
# Gradient descent effect	Works well for bounded data	Works well for normally distributed data
# Algorithms that benefit most	Neural Nets, KNN, distance-based	Linear models (LR, SVM), PCA


# Let’s say your dataset has these columns:

# Feature	Range	Notes
# Age	18–70	Small range
# Salary	3,000–200,000	Large range
# Experience	0–30	Medium range

# Without scaling, gradient descent will mostly adjust based on “Salary” because it has the largest magnitude.

# If you apply:

# MinMaxScaler → everything becomes 0–1

# StandardScaler → everything becomes roughly around mean 0, std 1 (e.g., -2 to +2)

# Both solve the dominance issue, but StandardScaler is usually better when your data has outliers or isn’t bounded.
X_scaled_df = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
for i, column in enumerate(X_scaled_df.columns):
    plt.subplot(1, 3, i + 1)
    plt.scatter(X_scaled_df[column], Y, color='blue', alpha=0.6)
    plt.title(f'{column} vs Target')
    plt.xlabel(column)
    plt.ylabel('Target')

plt.tight_layout()
plt.show()


def normal_equations_solution(X, y):
    # (X.T * X)^(-1) * X.T * y
    from numpy.linalg import inv

    XT = X.T
    #return inv(XT.dot(X)).dot(XT).dot(y)
    return inv(XT.dot(X)).dot(XT.dot(y))

def do_test(X, t, optimal_weights):
     cost=cost_f(X,t,optimal_weights)
     print(f'Cost function is {cost}')


def do_predictions(X,optimal_weights):
    X = np.hstack([np.ones((X.shape[0], 1)), X])
    y_pred = np.dot(X, optimal_weights)
    return y_pred




# #| Method                     | Time Complexity              | Works Well When           | Notes                                                      |
# | -------------------------- | ---------------------------- | ------------------------- | ---------------------------------------------------------- |
# | **Batch Gradient Descent** | ( O(knd) )                   | ( d ) (features) is large | Iterative, suitable for large datasets and online learning |
# | **Normal Equation**        | ( O(nd^2 + d^3) )            | ( d ) is small            | Direct, no need for choosing learning rate or iterations   |
# | **Memory Usage**           | ( O(nd) )                    | Moderate                  | Needs to store X, y, and parameters                        |
# | **Scalability**            | Scales well with large ( n ) | Poor when ( d > 10^4 )    | Matrix inversion becomes expensive                         |
