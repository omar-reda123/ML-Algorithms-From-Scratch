import numpy as np
from sklearn.metrics import average_precision_score


def simple_average_precision(y_true, y_scores):
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    p=np.sum(y_true)
    if p == 0:  
        return 0.0
    #=============================
    sorted_indices=np.argsort(y_scores)[::-1]
    sorted_y_true=y_true[sorted_indices]
    #=============================
    true_positives = 0
    precision_sum = 0
    #=============================
    for i,bool_of_sorted_proba in enumerate(sorted_y_true):
        if(bool_of_sorted_proba==1):
            true_positives+=1
            precision=true_positives/(i+1) #i starts at 0
            precision_sum+=precision
    
    return precision_sum/p


if __name__ == '__main__':
    scores =       [0.8, 0.6, 0.3, 0.2, 0.9, 0.75, 0.81, 0.92]  # avoid duplicates
    ground_truth = [1  , 0  , 0  , 0  , 0  , 1   , 1   ,1]


    print(simple_average_precision(ground_truth, scores))
    print(average_precision_score(ground_truth, scores))