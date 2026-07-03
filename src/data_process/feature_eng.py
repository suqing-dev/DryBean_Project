from sklearn.preprocessing import StandardScaler, MinMaxScaler
from src.utils.logger import logger

def get_two_scaler(X_train, X_val, X_test):
    # Z-Score标准化
    std_scaler = StandardScaler()
    X_train_std = std_scaler.fit_transform(X_train)
    X_val_std = std_scaler.transform(X_val)
    X_test_std = std_scaler.transform(X_test)

    # MinMax归一化
    mm_scaler = MinMaxScaler()
    X_train_mm = mm_scaler.fit_transform(X_train)
    X_val_mm = mm_scaler.transform(X_val)
    X_test_mm = mm_scaler.transform(X_test)
    logger.info("生成两套特征：StandardScaler / MinMaxScaler")
    return (X_train_std, X_val_std, X_test_std), (X_train_mm, X_val_mm, X_test_mm)