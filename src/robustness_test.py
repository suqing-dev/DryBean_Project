from src.evaluate import evaluate_noise_robust
from src.utils.logger import logger

def run_robust_exp():
    logger.info("======== 启动噪声鲁棒性完整实验 ========")
    res_df = evaluate_noise_robust()
    logger.info("实验结束，结果汇总：")
    logger.info("\n" + res_df.to_string(index=False))
    # 新增绘图代码
    from src.utils.tools import plot_noise_acc_curve
    plot_noise_acc_curve(res_df)
    return res_df