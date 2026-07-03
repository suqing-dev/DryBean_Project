import pandas as pd
from src.utils.tools import CFG
from src.utils.logger import logger

def fill_missing_value(df: pd.DataFrame) -> pd.DataFrame:
    fill_method = CFG["data"]["missing_fill"]
    # 1. 先分离标签列
    label_col = df["Class"].copy()
    feature_df = df.drop("Class", axis=1)
    
    # 2. 强制所有特征转为数值，无法转的变成NaN
    for col in feature_df.columns:
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")
    
    # 3. 重新合并标签
    df = pd.concat([feature_df, label_col], axis=1)
    
    # 4. 筛选真正的数值列
    num_df = df.select_dtypes(include=["number"])
    num_cols = num_df.columns.tolist()
    logger.info(f"筛选出数值列：{num_cols}")
    
    if len(num_cols) == 0:
        logger.warning("没有数值特征，跳过填充")
        return df
    
    # 全局填充
    if fill_method == "median":
        df[num_cols] = df[num_cols].fillna(num_df.median())
    else:
        df[num_cols] = df[num_cols].fillna(num_df.mean())
        
    logger.info(f"缺失值填充完成，填充方式：{fill_method}")
    return df