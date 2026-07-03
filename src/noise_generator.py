import numpy as np
from src.utils.tools import CFG
from src.utils.logger import logger

def add_gaussian_noise(X, std):
    """给特征添加高斯噪声"""
    noise = np.random.normal(loc=0, scale=std, size=X.shape)
    X_noisy = X + noise
    logger.info(f"已添加高斯噪声，噪声强度 std={std}")
    return X_noisy

def get_noisy_feature_list(X_test_std):
    """根据配置生成多组不同强度噪声测试集"""
    std_list = CFG["noise"]["std_list"]
    noisy_set = {}
    for s in std_list:
        noisy_set[s] = add_gaussian_noise(X_test_std, s)
    return noisy_set