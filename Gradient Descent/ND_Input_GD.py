import numpy as np
from numpy.linalg import norm


def Gradient_Descent_Multi_Dimensional(f_deriv,initial_arary,learning_rate=0.001,precision=0.0001,max_iterations=1000):
    n=len(initial_arary)
    previous_array=np.array([float('inf')]*n)
    curr_array=np.array(initial_arary)

    iters=0
    while(norm(curr_array-previous_array)>precision and iters<max_iterations):
        previous_array=curr_array.copy()
        grad_array=f_deriv(curr_array)
        curr_array-= grad_array * learning_rate
        iters+=1
    return curr_array


def f(x, y):
        return 3 * (x + 2) ** 2 + (y - 1) ** 2       # 3(x + 2)² + (y - 1)²

def fderiv_dx(x, y):
    return 6 * (x + 2)

def fderiv_dy(x, y):
    return 2 * (y - 1)

def fderiv(state):
    x, y = state[0], state[1]
    return np.array([fderiv_dx(x, y), fderiv_dy(x, y)])

func_name = 'Gradient Descent on 2x² - 4x y + y⁴ + 2'

inital_x, inital_y = -5.0, 2.5
state = np.array([inital_x, inital_y])
mn =Gradient_Descent_Multi_Dimensional(fderiv, state)
print(f'The minimum found at state = {mn}')
# The minimum z exists at (x,y) = [-2.00730307  1.20259678]







