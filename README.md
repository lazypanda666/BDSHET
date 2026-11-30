

<!--
 * @Description   
 * @Author        lazypanda666
 * @Date          2026-11-30 21:18:11
-->
# BDSHET

## 1. 论文说明

本仓库是论文《基于玻尔兹曼偏离采样的无人系统恶意流量检测方法》（英文题目：*Malicious Traffic Detection for Unmanned Systems Based on Boltzmann Deviation Sampling*）的配套开源代码。本文提出的方法简称 BDSHET，面向无人系统通信链路的恶意流量检测与类别不平衡问题。

## 2. 代码仓库说明

本仓库提供论文相关实验的完整实现代码，包括数据预处理、特征处理、BDS 采样、HGB–ET 分类器训练、模型评估及实验结果生成等部分。具体包括：

- 原始 UNSW-NB15 官方 CSV 的校验、清洗与分组分层划分；
- 输入适配器拟合、冻结变换及模型输入矩阵生成；
- BDS 类别配额分配、类内偏离度计算与 Boltzmann 概率无放回抽样；
- HGB 与 ExtraTrees 训练、类别权重与 50:50 软投票；
- Accuracy、Macro-P/R/F1、Macro-OvR-AUC、逐类指标、混淆矩阵与敏感性分析；
- 参数搜索和定向诊断的生成脚本。

## 3. 文件目录结构

```text
BDSHET/
├── README.md
├── requirements.txt
├── .gitignore
│
├── configs/
│   ├── final_official_test_evaluation.json
│   └── selected_validation_config.json
│
├── data/
│   ├── README.md
│   ├── raw/                 (.gitkeep)
│   ├── processed/           (.gitkeep)
│   └── model_inputs/        (.gitkeep)
│
├── preprocessing/
│   └── prepare_unsw_nb15.py
├── features/
│   └── prepare_model_inputs.py
├── sampling/
│   ├── bds_sampling.py
│   └── sampler.py
├── models/
│   └── model_components.py
├── evaluation/
│   └── evaluate_final_official_test.py
├── experiments/
│   ├── optimize_sampling_and_trees.py
│   └── focused_quota_weight_validation.py
└── outputs/                 (.gitkeep)
```

各目录用途：

| 目录 / 文件                                      | 用途                                                         |
| ------------------------------------------------ | ------------------------------------------------------------ |
| `configs/final_official_test_evaluation.json`    | 最终评估使用的固定配置：数据路径、采样参数、树模型参数与投票权重 |
| `configs/selected_validation_config.json`        | 参数搜索在验证集上选出的配置记录                             |
| `data/README.md`                                 | 数据准备说明：所需文件、字段、标签与处理顺序                 |
| `data/raw/`                                      | 放置两个官方原始 CSV（本仓库不包含数据）                     |
| `data/processed/`                                | 清洗与划分后的中间 CSV 及审计信息                            |
| `data/model_inputs/`                             | 冻结变换后的 NPZ 输入矩阵与元数据                            |
| `preprocessing/prepare_unsw_nb15.py`             | 数据清洗、分组分层划分与划分清单生成                         |
| `features/prepare_model_inputs.py`               | 类别编码、缩放、60 维输入构建与采样视图导出                  |
| `sampling/sampler.py`                            | 类内偏离度、马氏距离与配额分配                               |
| `sampling/bds_sampling.py`                       | 类内分位排名、Boltzmann 概率与无放回抽样                     |
| `models/model_components.py`                     | 类别映射、21 维派生特征构建与类别权重计算                    |
| `evaluation/evaluate_final_official_test.py`     | 最终训练与官方测试评估主入口                                 |
| `experiments/optimize_sampling_and_trees.py`     | 采样与树模型参数搜索                                         |
| `experiments/focused_quota_weight_validation.py` | 配额与类别权重的定向验证诊断                                 |
| `outputs/`                                       | 所有脚本的运行输出目录，默认不纳入版本控制                   |

## 4. 运行环境与依赖

已在 Python 3.11.9 环境下验证。依赖及验证版本如下：

- NumPy 2.4.4
- pandas 3.0.2
- scikit-learn 1.8.0
- joblib 1.5.3

## 5. 数据准备

本仓库不包含原始数据集，也不包含真实训练集、验证集、测试集或实验生成文件。实验使用公开数据集 **UNSW-NB15**。
论文使用的官方划分为：
- 官方训练文件：175,341 条流记录；
- 官方测试文件：82,332 条流记录。
请以数据集官方发布渠道为准获取这两个 CSV 文件。
