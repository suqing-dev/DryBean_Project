import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from src.utils.tools import CFG, save_table
from src.utils.logger import logger
from src.data_process.clean_label import fix_label
from src.data_process.fill_missing import fill_missing_value
from src.data_process.outlier_handle import drop_outlier
from src.data_process.feature_eng import get_two_scaler

def load_raw_data():
    train = pd.read_csv(CFG["data"]["train_path"])
    val = pd.read_csv(CFG["data"]["val_path"])
    test = pd.read_csv(CFG["data"]["test_path"])
    logger.info(f"原始数据加载完成：train{len(train)}, val{len(val)}, test{len(test)}")
    return train, val, test

def clean_pipeline(df):
    df = fix_label(df)
    df = fill_missing_value(df)
    df = drop_outlier(df)
    return df

def get_process_dataset():
    train_raw, val_raw, test_raw = load_raw_data()
    train_clean = clean_pipeline(train_raw)
    val_clean = clean_pipeline(val_raw)
    test_clean = clean_pipeline(test_raw)

    # 拆分特征与标签
    X_train = train_clean.drop("Class", axis=1)
    y_train = train_clean["Class"]
    X_val = val_clean.drop("Class", axis=1)
    y_val = val_clean["Class"]
    X_test = test_clean.drop("Class", axis=1)
    y_test = test_clean["Class"]

    # 类别标签编码
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_val_enc = le.transform(y_val)
    y_test_enc = le.transform(y_test)
    logger.info(f"标签编码完成，总类别数：{len(le.classes_)}")

    # 获取标准化、归一化两套特征
    std_data, mm_data = get_two_scaler(X_train, X_val, X_test)
    X_train_std, X_val_std, X_test_std = std_data
    X_train_mm, X_val_mm, X_test_mm = mm_data

    # ========== 新增绘图代码（中文、无重复柱子、自动保存）==========
    # 解决matplotlib中文乱码
    plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
    plt.rcParams["axes.unicode_minus"] = False

    plt.figure(figsize=(14, 6))
    train_label_cnt = y_train.value_counts()
    plt.bar(train_label_cnt.index, train_label_cnt.values)
    plt.xticks(rotation=45)
    plt.xlabel("豆子类别")
    plt.ylabel("样本数量")
    plt.title("数据集各类别样本分布柱状图")
    plt.tight_layout()
    # 保存到图表文件夹
    plt.savefig("./outputs/charts/label_dist.png", dpi=300)
    plt.show()
    # ==========================================================

    return {
        "X_train_raw": X_train, "X_val_raw": X_val, "X_test_raw": X_test,
        "X_train_std": X_train_std, "X_val_std": X_val_std, "X_test_std": X_test_std,
        "X_train_mm": X_train_mm, "X_val_mm": X_val_mm, "X_test_mm": X_test_mm,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "y_train_enc": y_train_enc, "y_val_enc": y_val_enc, "y_test_enc": y_test_enc,
        "label_encoder": le
    }