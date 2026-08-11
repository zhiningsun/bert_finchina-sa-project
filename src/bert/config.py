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


if __name__ == '__main__':
    # 测试
    conf = Config()
