@echo off
echo 安装依赖
pip install -r requirements.txt
echo 1.数据分析
python main.py --task analysis
echo 2.数据预处理
python main.py --task preprocess
echo 3.训练全部模型
python main.py --task train --model all
echo 4.模型评估
python main.py --task test --model all
echo 5.鲁棒性噪声实验
python main.py --task noise_test
echo 6.导出全部指标表格
python main.py --task export_result
pause