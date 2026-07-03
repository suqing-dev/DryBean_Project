import pandas as pd
import numpy as np
from src.utils.tools import CFG
from src.utils.logger import logger

def drop_outlier(df: pd.DataFrame) -> pd.DataFrame:
    sigma = CFG["data"]["outlier_sigma"]
    feature_cols = df.drop("Class", axis=1).columns.tolist()
    origin_cnt = len(df)
    for col in feature_cols:
        mean = df[col].mean()
        std = df[col].std()
        low = mean - sigma * std
        high = mean + sigma * std
        df = df[(df[col] >= low) & (df[col] <= high)]
    after_cnt = len(df)
    logger.info(f"异常值过滤，原始{origin_cnt}条，剩余{after_cnt}条，移除{origin_cnt - after_cnt}条")
    return df