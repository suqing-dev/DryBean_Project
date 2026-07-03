import logging
# 屏蔽matplotlib字体警告，不再打印not found刷屏日志
logging.getLogger("matplotlib.font_manager").disabled = True

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from src.dataset import load_raw_data
from src.data_process.clean_label import fix_label
from src.utils.tools import save_figure, save_table, CFG
from src.utils.logger import logger

def analysis_task():
    # 中文字体兼容（Windows只用SimHei，只写一次，删掉重复行）
    plt.rcParams["font.family"] = "SimHei"
    plt.rcParams["axes.unicode_minus"] = False

    train, val, test = load_raw_data()
    # 每份数据单独清洗
    train = fix_label(train)
    val = fix_label(val)
    test = fix_label(test)
    all_df = pd.concat([train, val, test], axis=0)

    # 新增：全部转为小写，消除大小写区分
    all_df["Class"] = all_df["Class"].str.lower()

    # 错别字映射统一合并到标准小写名称
    map_dict = {
        "d3rmas0n": "dermason",
        "h0r0z": "horoz",
        "s3k3r": "seker",
        "b0mbay": "bombay",
        "cal i": "cali"
    }
    all_df["Class"] = all_df["Class"].replace(map_dict)

    # 1. 缺失值统计并保存表格+绘图
    miss_stat = all_df.isnull().sum().reset_index()
    miss_stat.columns = ["字段", "缺失数量"]
    save_table(miss_stat, "missing_stat")
    plt.figure(figsize=(12, 6))
    sns.barplot(x="字段", y="缺失数量", data=miss_stat)
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("特征字段")
    plt.ylabel("缺失样本数")
    plt.title("各字段缺失值统计")
    save_figure("missing_bar")

    # 2. 标签类别分布（现在只会7根柱子）
    label_cnt = all_df["Class"].value_counts().reset_index()
    label_cnt.columns = ["豆子类别", "样本数量"]
    save_table(label_cnt, "label_distribution")
    plt.figure(figsize=(14, 5))
    sns.barplot(x="豆子类别", y="样本数量", data=label_cnt)
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("豆子类别")
    plt.ylabel("样本数量")
    plt.title("数据集各类别样本分布柱状图")
    save_figure("label_dist")

    # 3. 打印脏标签检测结果
    dirty_labels = [k for k in CFG["data"]["label_correct"].keys() if k in all_df["Class"].unique()]
    logger.info(f"检测到原始脏标签：{dirty_labels}")
    logger.info("数据分析任务全部执行完毕，图表与统计表格已导出")