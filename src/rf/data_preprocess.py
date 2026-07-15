"""
概述：rf模型所需数据
"""

# 导包
# import jieba  # 分词
import pandas as pd  # 数据读取，分析
from config import Config
import numpy as np
import jieba
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import warnings

warnings.filterwarnings('ignore')

# 加载配置类对象
config = Config()


def process_data(train_path, test_path, process_train_path, process_test_path, process_dev_path, process_train_path_csv,
                 process_test_path_csv, process_dev_path_csv):
    # ============================================================
    # 1. 加载数据
    # ============================================================
    df_train_raw = pd.read_json(train_path)
    df_test = pd.read_json(test_path)

    print(f"原始训练集大小: {len(df_train_raw)}")
    print(f"测试集大小: {len(df_test)}")
    # 快速查看DataFrame样本数据结构等
    # show_df_info(df_test)

    # ============================================================
    # 2. 数据清洗
    # ============================================================
    # 过滤掉 institution 为空或 text 为空的样本
    df_train_raw = df_train_raw[df_train_raw['institution'].map(len) > 0]
    df_train_raw = df_train_raw[df_train_raw['text'].notna() & (df_train_raw['text'] != '')]
    df_train_raw = df_train_raw.reset_index(drop=True)

    df_test = df_test[df_test['institution'].map(len) > 0]
    df_test = df_test[df_test['text'].notna() & (df_test['text'] != '')]
    df_test = df_test.reset_index(drop=True)

    print(f"清洗后训练集大小: {len(df_train_raw)}")
    print(f"清洗后测试集大小: {len(df_test)}")

    # ============================================================
    # 3. 提取分层标签（依据情感极性，而非预警类型）
    # ============================================================

    # --- 为训练集计算分层用的情感标签（原始细粒度） ---
    df_train_raw['stratify_sentiment_raw'] = df_train_raw['institution'].apply(get_main_sentiment)
    # 过滤掉 'unknown'
    df_train_raw = df_train_raw[df_train_raw['stratify_sentiment_raw'] != 'unknown'].reset_index(drop=True)

    # --- 合并为三大类，用于分层抽样 ---
    df_train_raw['stratify_sentiment'] = df_train_raw['stratify_sentiment_raw'].apply(merge_sentiment_level)

    # 【关键改动】过滤掉样本数 < 2 的【情感类别】，确保分层抽样不报错
    # 统计每个类别的数量
    sentiment_counts = df_train_raw['stratify_sentiment'].value_counts()
    # 实际工程中，更严格的做法是 >= 5，这里为了尽可能保留数据，设为 >= 2
    valid_sentiments = sentiment_counts[sentiment_counts >= 2].index
    df_train_raw = df_train_raw[df_train_raw['stratify_sentiment'].isin(valid_sentiments)].reset_index(drop=True)

    print(f"合并类别后，训练集大小: {len(df_train_raw)}")
    print(f"情感分布: \n{df_train_raw['stratify_sentiment'].value_counts()}")

    # ============================================================
    # 4. 划分训练集和验证集（【核心修改】stratify 依据改为情感极性）
    # ============================================================
    X = df_train_raw  # 特征（包含所有列）
    y = df_train_raw['stratify_sentiment']  # 标签  # 这里改了！！！
    train_idx, val_idx = train_test_split(
        X.index,
        test_size=0.1,
        stratify=y,
        random_state=42
    )

    df_train = X.loc[train_idx].reset_index(drop=True)
    df_val = X.loc[val_idx].reset_index(drop=True)

    print(f"训练集: {len(df_train)} 条")
    print(f"验证集: {len(df_val)} 条")

    # 打印看看拿到的第一个索引值
    # print(f"训练集第一个索引标签: {train_idx[0]}")
    # 输出：训练集第一个索引标签: 42
    # 验证：用这个索引取原数据的第一行
    # print(X.loc[train_idx[0]]['newscode'])  # 能正确取出这篇新闻的编码

    # 检查划分后的情感分布是否一致
    print("\n=== 主标签分布对比（训练集 vs 验证集） ===")
    print("\n训练集情感分布:")
    print(df_train['stratify_sentiment'].value_counts(normalize=True).mul(100).round(2).astype(str) + '%')
    print("\n验证集情感分布:")
    print(df_val['stratify_sentiment'].value_counts(normalize=True).mul(100).round(2).astype(str) + '%')

    # ==================== 5. 删除辅助列（main_label 仅用于划分，训练时不需要） ====================
    # df_train = df_train.drop(columns=['main_label'])
    # df_val = df_val.drop(columns=['main_label'])

    # ==================== 6. 最终输出结果 ====================
    print("\n" + "=" * 40)
    print(f"✅ 划分完成！")
    print(f"最终训练集大小: {len(df_train)}")
    print(f"最终验证集大小: {len(df_val)}")
    print(f"测试集大小（保持不变）: {len(df_test)}")
    print("=" * 40)

    # ============================================================
    # 5. 展开机构列表（explode）
    # ============================================================
    df_train_exp = explode_institution(df_train, keep_label=True)
    df_val_exp = explode_institution(df_val, keep_label=True)

    # 测试集也展开（但不保留 main_label，因为测试集没有标签或用于最终评估）
    # 如果测试集有标签，可保留；如果没有，则去掉
    df_test_exp = explode_institution(df_test, keep_label=False)

    # --- 【关键】对展开后的 sentiment_level 进行合并映射 ---
    for df_exp in [df_train_exp, df_val_exp]:
        if 'sentiment_level' in df_exp.columns:
            df_exp['sentiment_level'] = df_exp['sentiment_level'].apply(merge_sentiment_level)

    # 测试集可能没有 sentiment_level（真实预测场景），如果有则映射
    if 'sentiment_level' in df_test_exp.columns:
        df_test_exp['sentiment_level'] = df_test_exp['sentiment_level'].apply(merge_sentiment_level)
    else:
        df_test_exp['sentiment_level'] = None  # 占位，保持列一致

    print(f"展开后训练集: {len(df_train_exp)} 行")
    print(f"展开后验证集: {len(df_val_exp)} 行")
    print(f"展开后测试集: {len(df_test_exp)} 行")

    # ============================================================
    # 6. 标签编码（用于模型训练）
    # ============================================================
    # 只使用训练集的标签进行拟合
    # LabelEncoder 是一个将“文本/任意类别标签”转换为“从 0 开始的连续整数”的工具
    le = LabelEncoder()
    df_train_exp['sentiment_encoded'] = le.fit_transform(df_train_exp['sentiment_level'])
    df_val_exp['sentiment_encoded'] = le.transform(df_val_exp['sentiment_level'])

    # 如果有测试集标签，也进行编码
    if 'sentiment_level' in df_test_exp.columns:
        df_test_exp['sentiment_encoded'] = le.transform(df_test_exp['sentiment_level'])

    print(f"情感极性类别: {le.classes_}")

    # ============================================================
    # 7. 文本预处理（中文分词 + 清洗）
    # ============================================================
    # 应用预处理
    print("正在预处理训练集文本...")
    df_train_exp['processed_text'] = df_train_exp.apply(combine_and_cut, axis=1)

    print("正在预处理验证集文本...")
    df_val_exp['processed_text'] = df_val_exp.apply(combine_and_cut, axis=1)

    print("正在预处理测试集文本...")
    df_test_exp['processed_text'] = df_test_exp.apply(combine_and_cut, axis=1)

    # 检查是否有空文本
    empty_train = (df_train_exp['processed_text'].str.len() == 0).sum()
    empty_val = (df_val_exp['processed_text'].str.len() == 0).sum()
    print(f"训练集空文本数: {empty_train}")
    print(f"验证集空文本数: {empty_val}")

    # ============================================================
    # 7. 【核心】保存预处理后的数据到 CSV
    # ============================================================
    # 定义所有可能需要的列（加上 'title'）
    all_possible_cols = [
        'newscode',
        'title',  # 【新增】保留原始标题，方便肉眼查看和后续调试
        'ins_name',
        'sentiment_level',
        # 'sentiment_encoded',
        'label_type',
        'PriOrSec',
        'processed_text',  # 这个是包含标题+正文的分词结果
    ]

    # 训练集和验证集保留全部
    train_cols = [col for col in all_possible_cols if col in df_train_exp.columns]
    val_cols = [col for col in all_possible_cols if col in df_val_exp.columns]

    # 测试集不要 main_label
    test_cols = [col for col in all_possible_cols if col != 'main_label' and col in df_test_exp.columns]

    # 保存 Parquet:
    df_train_exp[train_cols].to_parquet(process_train_path, index=False)
    df_val_exp[val_cols].to_parquet(process_dev_path, index=False)
    df_test_exp[test_cols].to_parquet(process_test_path, index=False)
    # 保存 csv:
    df_train_exp[train_cols].to_csv(process_train_path_csv, index=False, encoding='utf-8-sig')
    df_val_exp[val_cols].to_csv(process_dev_path_csv, index=False, encoding='utf-8-sig')
    df_test_exp[test_cols].to_csv(process_test_path_csv, index=False, encoding='utf-8-sig')

    print("\n" + "=" * 60)
    print("✅ 预处理完成！数据已保存至当前目录：")
    print("=" * 60)
    print(f"训练集形状: {df_train_exp.shape}")
    print(f"验证集形状: {df_val_exp.shape}")
    print(f"测试集形状: {df_test_exp.shape}")


def combine_and_cut(row):
    """
    预处理时，把标题拼进正文
    :param row:每行内容
    :return:分词后数据
    """
    # 将标题和正文用句号连接（防止两个句子粘连）
    combined = str(row['title']) + "。" + str(row['text'])
    return preprocess_text(combined)


def preprocess_text(text, use_jieba=True):
    """
    文本预处理函数
    - 去除特殊字符
    - 中文分词（jieba）
    """
    if not isinstance(text, str):
        return ""

    # 1. 去除特殊字符（保留中文、英文、数字）
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)

    # 2. 去除多余空格
    text = re.sub(r'\s+', ' ', text).strip()

    if use_jieba:
        # 3. 中文分词
        words = jieba.lcut(text)
        return ' '.join(words)
    else:
        return text


def explode_institution(df, keep_label=True):
    """
    将 institution 列表展开为多行
    keep_label: 是否保留 main_label 列（用于训练/验证集）
    """
    df_exp = df.explode('institution').reset_index(drop=True)

    # 将 institution 列中的字典拆分为独立列
    inst_df = pd.json_normalize(df_exp['institution'])

    # 合并
    df_exp = pd.concat([df_exp.drop(columns=['institution']), inst_df], axis=1)

    if not keep_label:
        df_exp = df_exp.drop(columns=['main_label'], errors='ignore')

    return df_exp


# 定义情感映射字典：将细粒度标签合并为 3 大类
def merge_sentiment_level(sentiment):
    """
    将 -3, -2, -1 合并为 'negative'（负面）
    将 0 保留为 'neutral'（中性）
    将 1, 2 合并为 'positive'（正面）
    """
    if sentiment in ['-3', '-2', '-1']:
        return 'negative'
    elif sentiment == '0':
        return 'neutral'
    elif sentiment in ['1', '2']:
        return 'positive'
    else:
        return sentiment  # 保留 unknown 等异常值


def get_main_sentiment(inst_list):
    """【新增】提取主机构的情感极性（-3, -2, -1, 0, 1, 2），用于分层抽样"""
    if not inst_list:
        return 'unknown'
    # 优先取 PriOrSec==1（主标签）的情感
    for inst in inst_list:
        if inst.get('PriOrSec') == 1:
            return inst.get('sentiment_level', 'unknown')
    # 如果没有主标签，取第一个机构的情感
    return inst_list[0].get('sentiment_level', 'unknown')


def get_main_label(inst_list):
    """
    从 institution 列表中提取主标签（PriOrSec==1）
    如果没有主标签，则取第一个机构的 label_type；若列表为空，返回 'unknown'
    """
    if not inst_list:  # 处理空列表
        return 'unknown'

    for inst in inst_list:
        if inst.get('PriOrSec') == 1:
            return inst.get('label_type', 'unknown')

    # 如果没有找到 PriOrSec==1，取第一个
    return inst_list[0].get('label_type', 'unknown')


def show_df_info(df_data):
    """
    快速查看DataFrame样本数据结构等
    :param df_data: DataFrame数据
    :return: None
    """
    # # 1. 查看整体概览
    # print('shape-->', df_data.shape)          # (行数, 列数)
    # print('columns-->', df_data.columns)      # 所有列名
    # print('dtypes-->', df_data.dtypes)        # 每列数据类型
    # # 2. 查看实际数据样本
    # with pd.option_context('display.max_colwidth', None, 'display.max_columns', None):
    #     print("-" * 100)
    #     print('head-->\n', df_data.head(1))  # 只显示第一条，全部展开
    #     print("-" * 100)
    # # 3. 查看详细信息（含缺失值、内存占用）
    # print('info-->', df_data.info())
    # 2. 预处理：过滤掉 institution 为空列表的行（避免后续产生无效 NaN）
    df_data = df_data[df_data['institution'].map(len) > 0]
    # 3. 【核心】explode 炸裂：将列表中的每个机构字典拆成独立的一行
    df_exploded = df_data.explode('institution').reset_index(drop=True)
    # 4. 将 institution 列中的字典拆分为独立的 DataFrame 列（最优向量化方案）
    #    推荐使用 pd.json_normalize，性能优于 apply(pd.Series)
    inst_df = pd.json_normalize(df_exploded['institution'])
    # 5. 合并：丢掉原来的 institution 列，拼接上拆好的新列
    df_final = pd.concat([df_exploded.drop(columns=['institution']), inst_df], axis=1)
    # === 现在，df_final 已经是一张“扁平”的表格，每个机构占一行 ===
    # 包含字段：newscode, title, text, ins_name, sentiment_level, label_type, PriOrSec
    print("=== 数据概览 ===")
    print(f"展开后总行数（机构-新闻关系总数）：{len(df_final)}")
    print(df_final[['ins_name', 'sentiment_level', 'label_type', 'PriOrSec']].head())
    # === 6. 统计标签体系（核心需求） ===
    print("\n=== 情感极性（sentiment_level）分类及数量 ===")
    print(df_final['sentiment_level'].value_counts(dropna=False))
    print("\n=== 预警类型（label_type）分类及数量 ===")
    print(df_final['label_type'].value_counts(dropna=False))
    # === 7. 额外福利：交叉分析（看每种情感下有哪些预警类型） ===
    print("\n=== 情感极性 vs 预警类型 交叉表 ===")
    print(pd.crosstab(df_final['sentiment_level'], df_final['label_type']))
    # === 8. 额外福利：看主/次要标签的分布（PriOrSec=1为主标签，2为次标签） ===
    print("\n=== 主标签（PriOrSec=1）的预警类型分布 ===")
    print(df_final[df_final['PriOrSec'] == 1]['label_type'].value_counts())


def test_processes_data():
    """
    随机抽 3 条样本检查预处理后数据
    :return:
    """
    df_train = pd.read_parquet(config.process_train_datapath)
    print("【随机抽取 3 条样本检查】")

    # 随机抽取 3 条
    sample_df = df_train.sample(3, random_state=42)

    for idx, row in sample_df.iterrows():
        print(f"\n--- 样本索引: {idx} ---")
        print(f"机构: {row['ins_name']} | 标签: {row['sentiment_level']}")
        # print(f"机构: {row['ins_name']} | 标签: {row['sentiment_encoded']}")
        # 只显示分词文本的前 200 个字，看看开头切得对不对（如果太长可以限制）
        text_preview = row['processed_text']
        print(f"分词文本 (前150字): {text_preview[:150]}...")
        print("-" * 40)


# 测试
if __name__ == '__main__':
    # 保存处理后训练数据
    process_data(config.train_datapath, config.test_datapath,
                 config.process_train_datapath, config.process_test_datapath, config.process_dev_datapath,
                 config.process_train_datapath_csv, config.process_test_datapath_csv, config.process_dev_datapath_csv)
    # test_processes_data()
