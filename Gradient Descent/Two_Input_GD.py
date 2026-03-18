import numpy as np
from numpy.linalg import norm


def Gradient_Descent_Two_Dimensional(fx_deriv,fy_deriv,initial_x,initial_y,learning_rate=0.001,precision=0.0001,max_iterations=1000):
    previous_XY=np.array([float('inf'),float('inf')])
    curr_XY=np.array([initial_x,initial_y])

    iters=0
    while(norm(curr_XY-previous_XY)>precision and iters<max_iterations):
        previous_XY=curr_XY.copy()

        grad_X=fx_deriv(curr_XY[0],curr_XY[1])
        grad_Y=fy_deriv(curr_XY[0],curr_XY[1])

        grad_XY=np.array([grad_X,grad_Y])

        curr_XY-=grad_XY * learning_rate
        iters+=1
    return curr_XY

def f(x, y):
        return 3 * (x + 2) ** 2 + (y - 1) ** 2       # 3(x + 2)² + (y - 1)²

def fderiv_dx(x, y):
        return 6 * (x + 2)

def fderiv_dy(x, y):
        return 2 * (y - 1)


inital_x, inital_y = -5.0, 2.5
xy_list = Gradient_Descent_Two_Dimensional(fderiv_dx, fderiv_dy, inital_x, inital_y)
print(xy_list)



