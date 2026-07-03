# DryBean_Project 干豆多分类实验
基于Dry Bean公开数据集实现7类干豆品种分类，完整完成数据清洗、多模型训练、过拟合分析、噪声鲁棒性对比实验。

## 一、项目目录结构
DryBean_Project
├── config/ # 全局配置文件，存放路径、标签映射、超参数
├── data/ # 原始数据集 train/val/test 三份 CSV
├── src/
│ ├── data_process/ # 数据清洗流水线：标签清洗、缺失填充、特征标准化
│ ├── models/ # 模型封装：逻辑回归、随机森林、XGBoost
│ ├── utils/ # 通用工具：日志、图表 / 表格导出
│ ├── data_analysis_01.py # 数据集可视化分析
│ ├── dataset.py # 数据集加载与预处理整合
│ ├── train.py # 模型训练，输出训练 / 验证集准确率
│ ├── noise_generator.py # 高斯噪声生成工具
│ └── robustness_test.py # 噪声鲁棒性对比实验
├── main.py # 项目统一运行入口
├── requirements.txt # Python 依赖清单
└── run.bat # Windows 一键启动脚本

## 二、数据清洗流程
1. 脏标签清洗：统一小写、修正特殊错别字标签，规整为7类标准干豆类别
2. 缺失值填充：对周长、坚实度特征使用均值填充
3. 特征标准化：消除16维几何特征量纲差异
4. 异常值识别：过滤几何特征极端离群样本

## 三、实验模型
1. 逻辑回归：线性基准模型，几乎无过拟合，泛化能力最优
2. 随机森林：集成树模型拟合能力强，但过拟合最明显
3. XGBoost：梯度提升树，过拟合程度介于两者之间

## 四、三大实验运行命令
1. 数据集探索分析（绘制缺失、分布图表）

```bash
python main.py --task analysis
2. 模型训练与过拟合对比
python main.py --task train
3. 0.1/0.3/0.5 三级噪声鲁棒性测试
python main.py --task robust
五、环境部署
1. 新建本地虚拟环境 venv
2. 一键安装全部依赖：
pip install -r requirements.txt
