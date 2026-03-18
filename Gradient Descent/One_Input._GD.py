import numpy as np


def Gradient_Descent_One_Dimensional(f_deriv,initial_x,learning_rate=0.001,precision=0.0001,max_iterations=1000):
    previous_x=float('inf')
    curr_x=initial_x

    iters=0
    while(abs(curr_x-previous_x)>precision ):
        previous_x=curr_x

        grad=f_deriv(curr_x)

        curr_x-=grad*learning_rate
        iters+=1
    print(iters)
    return curr_x
        
def func(X):
    f= (3 * X **2)+ (2* X)
    return f
def func_derv(X):
    df_dx= (6 * X) +2
    return df_dx

if __name__ == '__main__':
    initial_Xs=[-7.5, 5, -1/10]
    for x in initial_Xs:
        X_MINIMUS=[Gradient_Descent_One_Dimensional(func_derv,x)] 
    
        print(X_MINIMUS)



