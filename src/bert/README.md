
project/
├── config.py                 # 所有超参数配置
├── data_utils.py             # 数据加载、清洗、划分、展开、文本预处理
├── dataset_util.py                # PyTorch Dataset 与标签编码
├── model.py                  # 多任务BERT模型（支持Focal Loss + 类别权重）
├── train.py                  # 训练循环（手动，支持自定义损失）
├── evaluate.py               # 评估函数（生成详细分类报告，支持高频预警类型过滤）
├── predict.py                # 单条/批量预测函数（加载模型）
├── main.py                   # 入口脚本：依次执行预处理、训练、评估
└── README.md                 # 运行说明（可选）

正确的运行方式
# 1. 预处理数据（生成 parquet 文件）
python main.py --preprocess

# 2. 训练模型（需要较长时间）
python main.py --train

# 3. 评估测试集
python main.py --evaluate

如果您想启动 API 服务，请运行：
python api_flask_server.py


