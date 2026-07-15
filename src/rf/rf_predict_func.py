import pandas as pd
import re
import jieba
import pickle
import warnings
from config import Config

# 加载配置
conf = Config()
# 忽略警告信息
warnings.filterwarnings('ignore')


# ============================================================
# 1. 加载训练好的模型组件（全局加载，只执行一次）
# ============================================================
def load_model_components():
    """加载训练阶段保存的三个核心文件"""
    with open(conf.tfidf_model_save_path, 'rb') as f:
        tfidf = pickle.load(f)

    with open(conf.rf_model_save_path, 'rb') as f:
        rf_model = pickle.load(f)

    with open(conf.xgb_model_save_path, 'rb') as f:
        xgb_model = pickle.load(f)

    with open(conf.label_encoder_save_path, 'rb') as f:
        le = pickle.load(f)

    return tfidf, rf_model, xgb_model, le


# 全局加载（适合部署为 API 服务，只加载一次，常驻内存）
TFIDF, RF_MODEL, XGB_MODEL, LE = load_model_components()


# ============================================================
# 2. 文本预处理函数（必须和训练时完全一致）
# ============================================================
def preprocess_single_text(text, title=""):
    """
    对单条新闻进行预处理（清洗 + 结巴分词）
    注意：这里只做分词，不停用词（停用词在 TF-IDF 内部过滤）
    """
    if not isinstance(text, str):
        text = ""
    if not isinstance(title, str):
        title = ""

    # 拼接标题和正文（训练时就是这么干的）
    combined = title + "。" + text

    # 去除特殊字符（保留中文、英文、数字）
    combined = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', combined)
    # 去除多余空格
    combined = re.sub(r'\s+', ' ', combined).strip()

    # 结巴分词
    words = jieba.lcut(combined)
    return ' '.join(words)


# ============================================================
# 3. 核心预测函数（对外提供服务）
# ============================================================
def rf_predict_sentiment(text, title="", return_proba=False):
    """
    输入单条新闻的标题和正文，输出情感预测结果

    参数：
        text (str): 新闻正文（必填）
        title (str): 新闻标题（选填，建议填上提升准确率）
        return_proba (bool): 是否返回各情感类别的概率（默认 False）

    返回：
        dict: {
            'sentiment': str,  # 预测的情感等级，如 '-1', '0', '1'
            'label': str,      # 对应的业务标签（同 sentiment）
            'proba': dict      # 可选，各情感的概率分布
        }
    """
    # 步骤1：预处理文本
    processed_text = preprocess_single_text(text, title)

    # 步骤2：TF-IDF 向量化（必须用训练时拟合好的向量器）
    X_input = TFIDF.transform([processed_text])  # 注意要传列表

    # 步骤3：模型预测（数字编码）
    pred_encoded = RF_MODEL.predict(X_input)[0]

    # 步骤4：解码回原始情感标签（-2, -1, 0, 1, 2）
    pred_label = LE.inverse_transform([pred_encoded])[0]

    # 步骤5（可选）：获取概率分布
    result = {
        'sentiment': pred_label,
        'label': pred_label  # 二者相同，保留两个字段方便拓展
    }

    if return_proba:
        proba_array = RF_MODEL.predict_proba(X_input)[0]
        proba_dict = dict(zip(LE.classes_, proba_array))
        result['proba'] = proba_dict

    return result


def xgb_predict_sentiment(text, title="", return_proba=False):
    """
    输入单条新闻的标题和正文，输出情感预测结果

    参数：
        text (str): 新闻正文（必填）
        title (str): 新闻标题（选填，建议填上提升准确率）
        return_proba (bool): 是否返回各情感类别的概率（默认 False）

    返回：
        dict: {
            'sentiment': str,  # 预测的情感等级，如 '-1', '0', '1'
            'label': str,      # 对应的业务标签（同 sentiment）
            'proba': dict      # 可选，各情感的概率分布
        }
    """
    # 步骤1：预处理文本
    processed_text = preprocess_single_text(text, title)

    # 步骤2：TF-IDF 向量化（必须用训练时拟合好的向量器）
    X_input = TFIDF.transform([processed_text])  # 注意要传列表

    # 步骤3：模型预测（数字编码）
    pred_encoded = XGB_MODEL.predict(X_input)[0]

    # 步骤4：解码回原始情感标签（-2, -1, 0, 1, 2）
    pred_label = LE.inverse_transform([pred_encoded])[0]

    # 步骤5（可选）：获取概率分布
    result = {
        'sentiment': pred_label,
        'label': pred_label  # 二者相同，保留两个字段方便拓展
    }

    if return_proba:
        proba_array = XGB_MODEL.predict_proba(X_input)[0]
        proba_dict = dict(zip(LE.classes_, proba_array))
        result['proba'] = proba_dict

    return result


# ============================================================
# 4. 批量预测函数（用于批量处理 DataFrame）
# ============================================================
def predict_batch(df, text_col='text', title_col='title'):
    """
    输入一个包含多篇新闻的 DataFrame，返回添加了预测结果的副本

    参数：
        df (pd.DataFrame): 必须包含 text_col 列，可包含 title_col
        text_col (str): 正文列名，默认 'text'
        title_col (str): 标题列名，默认 'title'，若无则传 None

    返回：
        pd.DataFrame: 原 DataFrame 加上 'predicted_sentiment' 列
    """
    results = []
    for idx, row in df.iterrows():
        text = row.get(text_col, "")
        title = row.get(title_col, "") if title_col else ""
        pred = rf_predict_sentiment(text, title)
        results.append(pred['sentiment'])

    df_copy = df.copy()
    df_copy['predicted_sentiment'] = results
    return df_copy


# ============================================================
# 5. 测试代码（运行后即可看到效果）
# ============================================================
if __name__ == "__main__":
    # 模拟一条新新闻
    test_title = "深交所向威尔泰发出问询函"
    test_text = "2023年5月24日，深交所向威尔泰（SZ 002058，收盘价：11.42元）发出问询函：针对“年报显示，报告期你公司实现营业收入约1.48亿元，同比下降39.7%；实现归属上市公司股东的净利润-2099.66万元，同比下降243.59%。报告期末，你公司净资产约1.6亿元，较期初减少11.5%。2023年一季报显示，你公司营业收入及净利润同比分别下滑21.07%、168.36%。”等情况，深交所提出包括“请结合公司业务开展情况、同行业可比公司情况、收入成本构成、费用等因素说明你公司2022年度和2023年一季度营业收入及净利润均下滑的原因及合理性，相关趋势是否持续，你公司持续经营能力是否存在不确定性，及你公司拟采取的改善经营状况的措施（如有）。请年审会计师发表核查意见”等要求。\n威尔泰的董事长是叶鹏智，男，52岁，学历背景为本科；总经理是俞世新，男，56岁，学历背景为硕士。\n截至发稿，威尔泰市值为16亿元。"
    # 单条预测
    result = rf_predict_sentiment(test_text, test_title, return_proba=True)
    print(f"rf预测情感: {result['sentiment']}")
    print(f"rf各情感概率: {result['proba']}")
    result = xgb_predict_sentiment(test_text, test_title, return_proba=True)
    print(f"xgb预测情感: {result['sentiment']}")
    print(f"xgb各情感概率: {result['proba']}")

    # 批量预测示例（假设你有一个 test_df）
    # df_with_pred = predict_batch(your_test_df)
    # df_with_pred.to_csv('batch_predictions.csv', index=False, encoding='utf-8-sig')
