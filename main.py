import argparse
import sys
# 强制把项目根目录加入Python检索路径
sys.path.append(".")

from src.utils.logger import logger
# 文件名已改为data_analysis_01，不再以数字开头
from src.data_analysis_01 import analysis_task
from src.robustness_test import run_robust_exp

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="干豆数据集分类与噪声鲁棒实验")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["analysis", "robust"],
        help="执行任务：analysis 数据分析 / robust 噪声鲁棒性实验"
    )
    args = parser.parse_args()

    logger.info(f"当前执行任务：{args.task}")
    if args.task == "analysis":
        analysis_task()
    elif args.task == "robust":
        run_robust_exp()
    logger.info("任务全部执行完毕！")