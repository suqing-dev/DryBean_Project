import sys
from pathlib import Path
# 把项目根目录加入搜索路径
sys.path.insert(0, str(Path(__file__).parent.parent))

# 下面是你原本所有导入
from src.dataset import get_process_dataset
from src.models.lr import LRModel
from src.models.rf import RFModel
from src.models.xgb import XGBModel
from src.utils.logger import logger
from src.utils.tools import CFG
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# 后面你原来的 train_all_models 函数不变
from src.dataset import get_process_dataset
from src.models.lr import LRModel
from src.models.rf import RFModel
from src.models.xgb import XGBModel
from src.utils.logger import logger

def train_all_models():
    data = get_process_dataset()
    X_train = data["X_train_std"]
    y_train = data["y_train_enc"]
    X_val = data["X_val_std"]
    y_val = data["y_val_enc"]

    model_list = [
        ("LogisticRegression", LRModel()),
        ("RandomForest", RFModel()),
        ("XGBoost", XGBModel())
    ]
    trained_models = {}
    for name, model in model_list:
        logger.info(f"==== 开始训练 {name} ====")
        model.fit(X_train, y_train)
        # 新增：计算并打印训练集准确率
        train_acc = model.evaluate(X_train, y_train)
        logger.info(f"{name} 训练集准确率：{train_acc:.4f}")
        val_acc = model.evaluate(X_val, y_val)
        trained_models[name] = model
        logger.info(f"{name} 验证集准确率：{val_acc:.4f}")

    return trained_models, data