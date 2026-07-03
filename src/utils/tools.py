import matplotlib.pyplot as plt
# 【全局中文修复，放在plt导入第一行，所有绘图自动生效】
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False  # 防止负号方框乱码

import pandas as pd
import os
import yaml
from src.utils.logger import logger

def load_config():
    cfg_path = "config/config.yaml"
    if not os.path.exists(cfg_path):
        logger.error(f"配置文件不存在：{cfg_path}")
        raise FileNotFoundError(f"缺少 config/config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg

def save_table(df, save_name):
    table_dir = "outputs/tables"
    os.makedirs(table_dir, exist_ok=True)
    save_path = os.path.join(table_dir, f"{save_name}.csv")
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    logger.info(f"表格已保存：{save_path}")

def save_figure(save_name):
    chart_dir = "outputs/charts"
    os.makedirs(chart_dir, exist_ok=True)
    save_path = os.path.join(chart_dir, f"{save_name}.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    logger.info(f"图表已保存：{save_path}")

# 全局统一配置，其他文件直接导入使用
CFG = load_config()
def plot_noise_acc_curve(df, save_name="noise_acc_curve"):
    import matplotlib.pyplot as plt
    # 复用全局中文配置
    plt.figure(figsize=(11, 6))
    model_list = df["模型"].unique()
    # 循环绘制每个模型的折线
    for model in model_list:
        data_sub = df[df["模型"] == model].sort_values("噪声强度")
        plt.plot(data_sub["噪声强度"], data_sub["准确率"], marker="o", linewidth=2, label=model)
    plt.xlabel("噪声强度")
    plt.ylabel("分类准确率")
    plt.title("各模型不同噪声强度下准确率变化曲线")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    chart_dir = "outputs/charts"
    os.makedirs(chart_dir, exist_ok=True)
    save_path = os.path.join(chart_dir, f"{save_name}.png")
    plt.savefig(save_path, dpi=200)
    plt.close()
    logger.info(f"噪声准确率折线图已生成：{save_path}")