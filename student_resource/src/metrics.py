import numpy as np

def smape(y_true, y_pred, eps=1e-8, percent=True):
    """
    Compute Symmetric Mean Absolute Percentage Error (SMAPE)

    Parameters:
    y_true : array-like of actual prices
    y_pred : array-like of predicted prices
    eps : small number to avoid division by zero
    percent : if True, returns value in percentage (0–200 range)

    Returns:
    SMAPE value (float)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    
    numerator = np.abs(y_true - y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred) + eps) / 2.0
    
    smape_value = np.mean(numerator / denominator)
    return 100 * smape_value if percent else smape_value
