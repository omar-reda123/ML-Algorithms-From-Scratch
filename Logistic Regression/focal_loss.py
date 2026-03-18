import numpy as np
import numpy as np

def focal_loss_with_class_weight(y_true, y_pred, alpha=0.25, gamma=2.0):
    """
    Compute focal loss for binary classification problem.
    """
    # 1. الاستقرار الرقمي (Numerical Stability)
    # نستخدم np.clip لمنع الاحتمالات من الوصول لـ 0 أو 1 بالضبط 
    # لتجنب حساب log(0) الذي يؤدي إلى خطأ رياضي (NaN أو Infinity)
    epsilon = 1e-7
    p = np.clip(y_pred, epsilon, 1.0 - epsilon)
    
    # 2. حساب الخسارة للكلاس الموجب (y = 1)
    # المعادلة: -alpha * y * (1-p)^gamma * log(p)
    term1 = -alpha * y_true * np.power((1 - p), gamma) * np.log(p)
    
    # 3. حساب الخسارة للكلاس السالب (y = 0)
    # المعادلة: -(1-alpha) * (1-y) * p^gamma * log(1-p)
    term2 = -(1 - alpha) * (1 - y_true) * np.power(p, gamma) * np.log(1 - p)
    
    # 4. جمع الجزئين معاً لكل البيانات
    loss = term1 + term2
    
    # 5. إرجاع المتوسط الكلي للخسارة
    return np.mean(loss)