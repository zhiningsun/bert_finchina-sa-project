import torch
import datetime
from transformers import BertTokenizer, BertConfig, BertModel

# 获取当前日期字符串
current_date = datetime.datetime.now().date().strftime("%Y%m%d")


# 配置类
class Config(object):
    def __init__(self):
        """
        配置类，包含模型和训练所需的各种参数。
        """
        self.RAW_TRAIN_PATH = "./data/train.json"
        self.RAW_TEST_PATH = "./data/test.json"
        self.PROCESSED_DATA_DIR = "./data/"
        self.TRAIN_EXPLODED = self.PROCESSED_DATA_DIR + "train_exploded.parquet"
        self.VAL_EXPLODED = self.PROCESSED_DATA_DIR + "val_exploded.parquet"
        self.TEST_EXPLODED = self.PROCESSED_DATA_DIR + "test_exploded.parquet"

        # self.MODEL_NAME = "bert-base-chinese"  # 模型名称
        self.MODEL_NAME = "hfl_rbt3"  # 轻量级中文 RoBERTa，3 层，速度快 5 倍
        self.MAX_LENGTH = 128
        self.BATCH_SIZE = 16
        self.EPOCHS = 10
        self.LEARNING_RATE = 2e-5
        self.WEIGHT_DECAY = 0.01
        self.WARMUP_RATIO = 0.1  # 预热步数占总步数比例
        self.FOCAL_GAMMA = 2.0  # Focal Loss 的 gamma 参数
        self.MAX_GRAD_NORM = 1.0  # 梯度裁剪

        # 模型训练+预测的时候  训练设备，如果GPU可用，则为cuda，否则为cpu
        self.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.RANDOM_SEED = 42

        # 预警类型评估时，只显示出现次数 >= 此值的类别，其余归为 "other"
        self.WARNING_TYPE_MIN_FREQ = 10

        self.encoder_save_path = "./models/encoders.pkl"
        self.model_save_path = "models/bert_multitask.pt"

        # # 路径
        # # 根目录
        # self.root_path = r'/Users/mima0000/Desktop/hm-study/code/finchina-sa-project/'
        # # 原始数据路径
        # self.train_datapath = self.root_path + 'data/raw/train.json'
        # self.test_datapath = self.root_path + 'data/raw/test.json'
        # # 类别文档
        # # self.class_path = self.root_path + "01-data/class.txt"
        # # 类别名列表
        # # self.class_list = [line.strip() for line in open(self.class_path, encoding="utf-8")]  # 类别名单
        #
        # # 处理后的数据路径
        # # parquet：
        # self.process_train_datapath = self.root_path + "data/processed/05-bert/train_process.parquet"
        # self.process_test_datapath = self.root_path + "data/processed/05-bert/test_process.parquet"
        # self.process_dev_datapath = self.root_path + "data/processed/05-bert/dev_process.parquet"
        #
        # # 模型训练保存路径
        # self.model_save_path = self.root_path + "models/05-bert/bert_multitask.pt"  # 模型训练结果保存路径
        # # self.model_save_path = self.root_path + "models/05-bert"  # 模型训练结果保存路径
        # self.output_dir = self.root_path + "src/05-bert/bert_results"  # 存放检查点（checkpoints）和日志的文件夹
        # self.encoder_save_path = self.root_path + "models/05-bert/encoders_epoch_3.pkl"  # 编码器保存路径
        #
        # # 模型训练+预测的时候  训练设备，如果GPU可用，则为cuda，否则为cpu
        # self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        #
        # self.bert_path = self.root_path + "src/05-bert/bert-base-chinese"  # 预训练BERT模型的路径
        #
        # # BertModel：不带投任务，用于特征提取
        # # BertForXXX：带头任务，比如BertForQuestionAnswering，这就是QA任务
        # self.bert_model = BertModel.from_pretrained(self.bert_path)  # 加载预训练BERT模型
        # self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)  # BERT模型的分词器
        # self.bert_config = BertConfig.from_pretrained(self.bert_path)  # BERT模型的配置
        #
        # # 参数
        # # self.num_classes = len(self.class_list)  # 类别数
        # self.num_epochs = 5  # epoch数
        # self.batch_size = 16  # mini-batch大小
        # self.pad_size = 128  # 每句话处理成的长度(短填长切)
        # self.learning_rate = 2e-5  # 学习率
        # self.num_labels = 3
        # self.dropout = 0.1
        # self.radom_seed = 42
        #
        # # 量化模型存放地址
        # # 注意: 量化的时候模型需要的设备首选是cpu
        # self.bert_model_quantization_model_path = self.root_path + "models/05-bert/bert_classifer_quantization_model.pt"  # 模型训练结果保存路径


if __name__ == '__main__':
    # 测试
    conf = Config()
    # print('conf.device-->', conf.device)
    # print('conf.class_list-->', conf.class_list)
    # print('conf.tokenizer-->', conf.tokenizer)
    # # 把token转换为id（文本数值化）
    # input_size = conf.tokenizer.convert_tokens_to_ids(["你", "好", "中", "人"])
    # print('input_size-->', input_size)
    # print('conf.bert_model-->', conf.bert_model)
    print('conf.bert_config-->', conf.bert_config)
