# data_utils.py
import pandas as pd
import re
import jieba
from sklearn.model_selection import train_test_split
from config import Config

# 加载配置
conf = Config()


def load_original_data(train_path, test_path):
    """加载原始 JSON，做基础清洗"""
    df_train = pd.read_json(train_path)
    df_test = pd.read_json(test_path)
    # 过滤空 institution 或空文本
    df_train = df_train[df_train['institution'].map(len) > 0]
    df_train = df_train[df_train['text'].notna() & (df_train['text'] != '')]
    df_test = df_test[df_test['institution'].map(len) > 0]
    df_test = df_test[df_test['text'].notna() & (df_test['text'] != '')]
    return df_train.reset_index(drop=True), df_test.reset_index(drop=True)


def get_main_sentiment(inst_list):
    """提取主机构的情感极性（优先 PriOrSec==1）"""
    if not inst_list:
        return 'unknown'
    for inst in inst_list:
        if inst.get('PriOrSec') == 1:
            return inst.get('sentiment_level', 'unknown')
    return inst_list[0].get('sentiment_level', 'unknown')


def split_train_val(df_train, test_size=0.2):
    """按主情感分层抽样划分训练/验证集"""
    df_train = df_train.copy()
    df_train['main_sentiment'] = df_train['institution'].apply(get_main_sentiment)
    # 丢弃 unknown
    df_train = df_train[df_train['main_sentiment'] != 'unknown']
    # 确保每个类别至少有2个样本（否则分层会报错）
    counts = df_train['main_sentiment'].value_counts()
    valid = counts[counts >= 2].index
    df_train = df_train[df_train['main_sentiment'].isin(valid)]
    X = df_train
    y = df_train['main_sentiment']
    train_idx, val_idx = train_test_split(
        X.index, test_size=test_size, stratify=y, random_state=conf.RANDOM_SEED
    )
    return X.loc[train_idx].reset_index(drop=True), X.loc[val_idx].reset_index(drop=True)


def explode_institution(df, keep_extra_cols=False):
    """展开 institution 列表，并拆出 sentiment_level, label_type, PriOrSec"""
    df_exp = df.explode('institution').reset_index(drop=True)
    inst_df = pd.json_normalize(df_exp['institution'])
    df_exp = pd.concat([df_exp.drop(columns=['institution']), inst_df], axis=1)
    if not keep_extra_cols:
        # 如果不保留额外列（如 main_sentiment），可以删除
        df_exp = df_exp.drop(columns=['main_sentiment'], errors='ignore')
    return df_exp


def preprocess_text(text, title=''):
    """清洗 + 结巴分词（不过滤停用词）"""
    if not isinstance(text, str):
        text = ""
    if not isinstance(title, str):
        title = ""
    combined = title + "。" + text
    combined = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', combined)
    combined = re.sub(r'\s+', ' ', combined).strip()
    words = jieba.lcut(combined)
    return ' '.join(words)


def prepare_and_save_data():
    """完整预处理流程：加载 -> 划分 -> 展开 -> 分词 -> 保存"""
    print("Loading original data...")
    df_train_raw, df_test_raw = load_original_data(
        conf.RAW_TRAIN_PATH, conf.RAW_TEST_PATH
    )
    print(f"Train: {len(df_train_raw)}, Test: {len(df_test_raw)}")

    print("Splitting train/val (stratified by main sentiment)...")
    df_train, df_val = split_train_val(df_train_raw, test_size=0.2)

    print("Exploding institutions...")
    df_train_exp = explode_institution(df_train, keep_extra_cols=True)
    df_val_exp = explode_institution(df_val, keep_extra_cols=True)
    df_test_exp = explode_institution(df_test_raw, keep_extra_cols=False)

    print("Tokenizing texts...")
    for df in [df_train_exp, df_val_exp, df_test_exp]:
        df['processed_text'] = df.apply(
            lambda row: preprocess_text(row.get('text', ''), row.get('title', '')),
            axis=1
        )

    # 保存为 parquet
    df_train_exp.to_parquet(conf.TRAIN_EXPLODED, index=False)
    df_val_exp.to_parquet(conf.VAL_EXPLODED, index=False)
    df_test_exp.to_parquet(conf.TEST_EXPLODED, index=False)

    print(f"Saved to {conf.TRAIN_EXPLODED}, {conf.VAL_EXPLODED}, {conf.TEST_EXPLODED}")
    return df_train_exp, df_val_exp, df_test_exp


def merge_to_binary(sentiment):
    """
    将细粒度情感（-3,-2,-1,0,1）合并为二分类：
    - 'negative': -1, -2, -3
    - 'non_negative': 0, 1
    """
    if sentiment in ['-1', '-2', '-3']:
        return 'negative'
    elif sentiment in ['0', '1']:
        return 'non_negative'
    else:
        return sentiment  # 保留 'unknown' 等


if __name__ == "__main__":
    prepare_and_save_data()
