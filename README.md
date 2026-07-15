# FinChina SA
The FinChina SA dataset and code from FinLLM@IJCAI'23 paper: 

**_Chinese Fine-Grained Financial Sentiment Analysis with Large Language Models_**

<https://link.springer.com/article/10.1007/s00521-024-10603-6>


## Code
First, the data needs to be processed into a conversational form like this:
```
{
    "conversations":[
        {
            "from":"human",
            "value":"question"
        },
        {
            "from":"gpt",
            "value":"answer"
        }
    ]
}
```
The code is in the src folder and you need to modify the configuration in the shell script.

#### Fine-tune
To fine-tune the model:

```
sh sft.sh
```


#### Inference
To run inference:

```
sh run_infer.sh
```

Our experiments is based on the following repo:
- [Longformer-chinese](https://github.com/SCHENLIU/longformer-chinese)
- [Chinese-LLaMA-Alpaca](https://github.com/ymcui/Chinese-LLaMA-Alpaca)
- [LLMZoo](https://github.com/FreedomIntelligence/LLMZoo)
- [ChatGLM](https://github.com/THUDM/ChatGLM-6B)
- [MedicalGPT](https://github.com/shibing624/MedicalGPT)


Thanks for their efforts to make the code and model weights public.

## Citation
If you find this project useful, please cite it using the following format

```
@article{lan2024chinese,
  title={Chinese fine-grained financial sentiment analysis with large language models},
  author={Lan, Yinyu and Wu, Yanru and Xu, Wang and Feng, Weiqiang and Zhang, Youhao},
  journal={Neural Computing and Applications},
  pages={1--10},
  year={2024},
  publisher={Springer}
}
```

# 项目结构
finchina-sa-project/
├── data/
│   ├── raw/          # 原始数据集
│   └── processed/    # 预处理后数据
├── notebooks/        # 探索性分析
├── src/
│   ├── preprocess.py # 预处理脚本
│   ├── train.py      # 训练脚本
│   └── evaluate.py   # 评估脚本
├── models/           # 保存训练好的模型
├── results/          # 结果与报告
└── requirements.txt


bert_project/
├── dataloader_utils.py          # 数据加载与 Dataset 定义
├── bert_classifer_model.py      # BERT 模型封装类
├── train.py                     # 训练主程序（含验证与保存）
├── predict.py                   # 单条文本预测函数
├── model2dev_utils.py           # 评估脚本（验证集/测试集）
├── api_flask_server.py          # Flask API 服务
├── api_local_test.py            # 本地 API 测试脚本
├── bert_model_quantization.py   # 模型动态量化
└── requirements_bert.txt        # 额外依赖


project/
├── config.py                 # 所有超参数配置
├── data_utils.py             # 数据加载、清洗、划分、展开、文本预处理
├── dataset.py                # PyTorch Dataset 与标签编码
├── model.py                  # 多任务BERT模型（支持Focal Loss + 类别权重）
├── train.py                  # 训练循环（手动，支持自定义损失）
├── evaluate.py               # 评估函数（生成详细分类报告，支持高频预警类型过滤）
├── predict.py                # 单条/批量预测函数（加载模型）
├── main.py                   # 入口脚本：依次执行预处理、训练、评估
└── README.md                 # 运行说明（可选）




