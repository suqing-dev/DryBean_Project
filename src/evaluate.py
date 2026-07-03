import pandas as pd
from src.train import train_all_models
from src.noise_generator import get_noisy_feature_list
from src.utils.tools import save_table, CFG
from src.utils.logger import logger

def evaluate_noise_robust():
    trained_models, data = train_all_models()
    X_test_clean = data["X_test_std"]
    y_test = data["y_test_enc"]
    noisy_dict = get_noisy_feature_list(X_test_clean)
    std_list = CFG["noise"]["std_list"]
    result_rows = []

    for model_name, model in trained_models.items():
        # 干净测试集准确率
        clean_acc = model.evaluate(X_test_clean, y_test)
        result_rows.append({
            "模型": model_name,
            "噪声强度": 0.0,
            "准确率": clean_acc
        })
        # 各噪声强度测试
        for std in std_list:
            X_noisy = noisy_dict[std]
            acc = model.evaluate(X_noisy, y_test)
            result_rows.append({
                "模型": model_name,
                "噪声强度": std,
                "准确率": acc
            })
    # 保存结果表格
    result_df = pd.DataFrame(result_rows)
    save_table(result_df, "noise_robust_result")
    logger.info("全部模型噪声鲁棒性评估完成，结果表格已保存")
    return result_df