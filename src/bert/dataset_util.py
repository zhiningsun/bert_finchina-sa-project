# dataset_util.py
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import pickle
from config import Config

# 加载配置
conf = Config()


class MultiTaskDataset(Dataset):
    """多任务数据集：同时返回情感标签和预警类型标签
    不在样本级别做 padding，由 DataLoader 的 DataCollatorWithPadding 动态处理
    """
    def __init__(self, texts, sentiment_labels, warning_labels, tokenizer, max_len):
        self.texts = texts
        self.sentiment_labels = sentiment_labels
        self.warning_labels = warning_labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=False,  # 不在此处 padding，交给 DataCollatorWithPadding 动态处理
            max_length=self.max_len,
        )
        return {
            'input_ids': inputs['input_ids'],
            'attention_mask': inputs['attention_mask'],
            'sentiment_label': torch.tensor(self.sentiment_labels[idx], dtype=torch.long),
            'warning_label': torch.tensor(self.warning_labels[idx], dtype=torch.long)
        }


def encode_labels(df, sentiment_col='sentiment_level', warning_col='label_type'):
    """拟合 LabelEncoder 并转换，返回编码后的 df 和 encoder 对象"""
    le_sent = LabelEncoder()
    # 将 sentiment_level 转为字符串，以防有数字
    df[sentiment_col] = df[sentiment_col].astype(str)
    df['sentiment_encoded'] = le_sent.fit_transform(df[sentiment_col])

    le_warn = LabelEncoder()
    df[warning_col] = df[warning_col].fillna('unknown').astype(str)
    df['warning_encoded'] = le_warn.fit_transform(df[warning_col])

    return df, le_sent, le_warn


def save_encoders(le_sent, le_warn, path=conf.encoder_save_path):
    with open(path, 'wb') as f:
        pickle.dump((le_sent, le_warn), f)


def load_encoders(path=conf.encoder_save_path):
    with open(path, 'rb') as f:
        return pickle.load(f)
