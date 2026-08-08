# FinChina SA — 中文金融新闻细粒度情感分析与预警分类

基于 [FinLLM@IJCAI'23](https://link.springer.com/article/10.1007/s00521-024-10603-6) 论文 **_Chinese Fine-Grained Financial Sentiment Analysis with Large Language Models_** 的数据集，对中文金融新闻进行**细粒度情感分析**（-3 到 +2）和**金融预警类型识别**。项目实现了两条技术路线：**BERT 多任务深度学习**与**传统机器学习（RF / XGBoost + TF-IDF）**，并提供 Flask API 和 Streamlit 部署界面。

---

## 目录

- [任务说明](#任务说明)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
  - [环境安装](#环境安装)
  - [BERT 路线](#bert-路线)
  - [RF / XGBoost 路线](#rf--xgboost-路线)
- [模型架构](#模型架构)
- [API 部署](#api-部署)
- [配置说明](#配置说明)
- [实验结果](#实验结果)
- [Citation](#citation)

---

## 任务说明

| 维度 | 详情 |
|------|------|
| **任务一：情感分类** | 对新闻中涉及的金融机构进行细粒度情感极性判断，标签为 **-3, -2, -1, 0, 1, 2**（从强烈负面到正面）。支持二分类模式（negative / non_negative） |
| **任务二：预警分类** | 识别金融预警事件类型，如监管处罚、经营风险、法律纠纷等 |
| **数据规模** | 训练集约 9,933 条，测试集约 1,103 条（每条含多个机构-情感对） |
| **领域** | 中文金融新闻 |

每条数据包含 `newscode`（新闻编号）、`title`（标题）、`text`（正文）和 `institution`（涉及的机构列表，每个机构包含机构名、情感等级、预警类型、主/次要标记）。

---

## 项目结构

```
finchina-sa-project/
├── data/
│   ├── raw/                        # 原始数据集（JSON）
│   │   ├── train.json              #   训练集 ~9,933 条
│   │   └── test.json               #   测试集 ~1,103 条
│   ├── stopwords.txt               # 中文停用词表（RF 路线使用）
│   └── processed/rf/               # RF 路线预处理后的数据
├── src/
│   ├── bert/                       # ★ BERT 深度学习路线
│   │   ├── config.py               #   超参数配置
│   │   ├── data_utils.py           #   数据加载、清洗、划分、展开、预处理
│   │   ├── dataset_util.py         #   PyTorch Dataset + LabelEncoder
│   │   ├── model.py                #   BERT 多任务分类器（Focal Loss）
│   │   ├── train.py                #   多分类训练（AMP + 早停 + 动态padding）
│   │   ├── binary_train.py         #   二分类训练（同上，含早停）
│   │   ├── evaluate.py             #   多分类测试集评估
│   │   ├── binary_evaluate.py      #   二分类测试集评估
│   │   ├── predict.py              #   多分类推理（模块级模型缓存）
│   │   ├── binary_predict.py       #   二分类推理（模块级模型缓存）
│   │   ├── main.py                 #   命令行入口（预处理/训练/评估）
│   │   ├── api_flask_server.py     #   Flask API 服务（端口 8008）
│   │   ├── api_local_test.py       #   API 本地测试脚本
│   │   └── data/                   #   运行时生成的预处理数据
│   └── rf/                         # ★ 传统机器学习路线
│       ├── config.py               #   配置（含绝对路径）
│       ├── data_preprocess.py      #   数据预处理管道
│       ├── rf-train.py             #   RF + XGBoost 训练
│       ├── rf_predict.py           #   模型评估
│       ├── rf_predict_func.py      #   推理函数
│       ├── api_flask_server.py     #   Flask API 服务
│       ├── api_local_client.py     #   交互式 API 客户端
│       ├── app_streamlit.py        #   Streamlit Web 界面
│       └── app_streamlit_run.py    #   Streamlit 启动脚本
├── models/                         # 训练好的模型文件（运行时生成）
├── results/                        # 预测结果
│   └── rf/submission_predictions.csv
└── requirements.txt                # Python 依赖
```

---

## 快速开始

### 环境安装

```bash
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install torch transformers pandas scikit-learn xgboost jieba flask streamlit tqdm
```

> **注意**：BERT 路线使用的预训练模型为 [hfl/rbt3](https://huggingface.co/hfl/rbt3)（哈工大讯飞联合实验室的 3 层轻量级中文 RoBERTa），首次运行时会自动从 HuggingFace Hub 下载。

### BERT 路线

```bash
cd src/bert

# 第一步：数据预处理（加载 → 划分训练/验证集 → 展开机构 → 保存 Parquet）
python main.py --preprocess

# 第二步：训练（默认使用二分类模式）
python main.py --train

# 第三步：评估
python main.py --evaluate
```

如需使用**多分类**模式（细粒度 -3 到 +2），修改 `src/bert/main.py`：

```python
# 将这两行：
from binary_train import train_main
from binary_evaluate import evaluate_on_test
# 改为：
from train import train_main
from evaluate import evaluate_on_test
```

### RF / XGBoost 路线

```bash
cd src/rf

# 第一步：数据预处理
python data_preprocess.py

# 第二步：训练 RF + XGBoost
python rf-train.py

# 第三步：评估
python rf_predict.py
```

---

## 模型架构

### BERT 多任务学习

```
输入文本 (title + text)
   │
   ▼
BERT (hfl/rbt3, 3-layer RoBERTa)
   │
   ▼
[CLS] token → Dropout(0.1)
   │
   ├── Linear(hidden, num_sentiment)  → 情感分类头
   └── Linear(hidden, num_warning)    → 预警类型分类头
```

| 特性 | 说明 |
|------|------|
| **预训练模型** | `hfl/rbt3`（3 层 RoBERTa，轻量高效） |
| **损失函数** | **Focal Loss**（γ=2.0），自动聚焦难分类样本，处理类别不平衡 |
| **优化器** | AdamW（lr=2e-5, weight_decay=0.01） |
| **学习率调度** | Linear Warmup（10% 步数）+ Linear Decay |
| **梯度管理** | 梯度裁剪（max_norm=1.0）+ 混合精度训练（AMP） |
| **显存优化** | 梯度检查点（Gradient Checkpointing）|
| **Padding** | 动态 padding（DataCollatorWithPadding），按 batch 最长样本填充 |
| **早停** | 双指标早停（加权 F1 提升 + 宏平均 F1 容忍度 0.01） |
| **随机种子** | 固定为 42（torch / numpy / random / cudnn） |

### RF / XGBoost + TF-IDF

| 特性 | 说明 |
|------|------|
| **特征提取** | TF-IDF（max_features=10,000, ngram_range=(1,2)） |
| **文本预处理** | jieba 分词 + 停用词过滤 |
| **Random Forest** | n_estimators=200, max_depth=15, class_weight='balanced' |
| **XGBoost** | n_estimators=200, max_depth=6, sample_weight 处理不平衡 |

---

## API 部署

### 启动服务

```bash
# BERT 路线（端口 8008）
cd src/bert && python api_flask_server.py

# RF / XGBoost 路线（端口 8008）
cd src/rf && python api_flask_server.py
```

### 端点说明

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/health` | 健康检查，返回 `{"status": "ok"}` |
| `POST` | `/predict` | 情感分析预测 |

### 请求示例

```bash
curl -X POST http://127.0.0.1:8008/predict \
  -H "Content-Type: application/json" \
  -d '{
    "title": "喜相逢七次冲击港股IPO 业务经营合规性等受关注",
    "text": "近日，汽车融资租赁服务提供商喜相逢第七次向港交所递交招股书...",
    "return_proba": true
  }'
```

### 响应示例

```json
{
  "sentiment": "negative",
  "warning_type": "监管处罚",
  "is_negative": true,
  "sentiment_proba": {
    "negative": 0.82,
    "non_negative": 0.18
  },
  "warning_proba": {
    "监管处罚": 0.65,
    "经营风险": 0.21,
    ...
  }
}
```

### Streamlit 可视化（RF 路线）

```bash
cd src/rf && streamlit run app_streamlit.py
```

---

## 配置说明

主要超参数在 `src/bert/config.py` 中（均可按需调整）：

```python
self.MODEL_NAME = "hfl_rbt3"    # 预训练模型（可替换为 bert-base-chinese）
self.MAX_LENGTH = 128            # 最大序列长度
self.BATCH_SIZE = 16             # 批次大小
self.EPOCHS = 10                 # 最大训练轮数
self.LEARNING_RATE = 2e-5        # 学习率
self.WEIGHT_DECAY = 0.01         # 权重衰减
self.WARMUP_RATIO = 0.1          # 预热步数比例
self.FOCAL_GAMMA = 2.0           # Focal Loss gamma
self.MAX_GRAD_NORM = 1.0         # 梯度裁剪阈值
self.RANDOM_SEED = 42            # 随机种子
```

早停参数在 `train.py` / `binary_train.py` 中：

```python
PATIENCE = 2       # 连续 PATIENCE 轮无提升则停止
TOLERANCE = 0.01   # 宏平均 F1 允许下降的幅度
```

---

## 实验结果

### BERT 路线（hfl/rbt3, 二分类）

| 指标 | 验证集 |
|------|--------|
| 情感分类 — 加权 F1 | —（待补充） |
| 情感分类 — 宏平均 F1 | —（待补充） |
| 预警类型 — 加权 F1 | —（待补充） |
| 预警类型 — 宏平均 F1 | —（待补充） |

> 运行 `python main.py --evaluate` 可生成完整的 `classification_report`。

### RF 路线

| 模型 | 准确率 | 加权 F1 |
|------|--------|---------|
| Random Forest | —（待补充） | —（待补充） |
| XGBoost | —（待补充） | —（待补充） |

---

## Citation

如果本项目对你有帮助，请引用原论文：

```bibtex
@article{lan2024chinese,
  title={Chinese fine-grained financial sentiment analysis with large language models},
  author={Lan, Yinyu and Wu, Yanru and Xu, Wang and Feng, Weiqiang and Zhang, Youhao},
  journal={Neural Computing and Applications},
  pages={1--10},
  year={2024},
  publisher={Springer}
}
```
