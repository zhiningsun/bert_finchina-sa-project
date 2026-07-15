# 导包
import pandas as pd  # 数据读取和处理
import pickle  # 用于模型和向量化器的序列化保存
from sklearn.feature_extraction.text import TfidfVectorizer  # 将文本转成数值特征(可以理解为: 词向量)
from sklearn.model_selection import train_test_split  # 训练集和测试集的划分
from sklearn.ensemble import RandomForestClassifier  # 随机森林分类器
# 模型评估指标: 准确率, 精准率, 召回率, F1-score, 分类报告, 混淆矩阵
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from config import Config  # 配置文件
from tqdm import tqdm  # 进度条
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
import xgboost as xgb

# 配置对象
conf = Config()

import warnings

warnings.filterwarnings('ignore')


def model2_train():
    # ============================================================
    # 1. 加载预处理好的数据
    # ============================================================
    df_train = pd.read_parquet(conf.process_train_datapath)
    df_val = pd.read_parquet(conf.process_dev_datapath)
    df_test = pd.read_parquet(conf.process_test_datapath)

    print(f"加载训练集: {len(df_train)} 行")
    print(f"加载验证集: {len(df_val)} 行")
    print(f"加载测试集: {len(df_test)} 行")

    # 检查是否有空文本，如果有则填充为空格（防止 TF-IDF 报错）
    df_train['processed_text'] = df_train['processed_text'].fillna('')
    df_val['processed_text'] = df_val['processed_text'].fillna('')
    df_test['processed_text'] = df_test['processed_text'].fillna('')

    # ============================================================
    # 2. 标签编码（LabelEncoder）
    # ============================================================
    # 注意：只对训练集进行 fit，验证集和测试集只做 transform
    le = LabelEncoder()
    df_train['sentiment_encoded'] = le.fit_transform(df_train['sentiment_level'])
    df_val['sentiment_encoded'] = le.transform(df_val['sentiment_level'])

    # 如果测试集有真实标签（用于评估），也转换；如果没有，跳过
    if df_test['sentiment_level'].notna().any():
        df_test['sentiment_encoded'] = le.transform(df_test['sentiment_level'])
    else:
        df_test['sentiment_encoded'] = None  # 占位

    print(f"情感极性类别映射: {dict(zip(le.classes_, range(len(le.classes_))))}")

    # ============================================================
    # 3. 加载停用词表（在这里定义，或从外部文件读取）
    # ============================================================
    # 读取停用词文件(停用词: 对分类无意义的词, 如: 的, 是等这些词), 按行分割为列表.
    stop_words = [line.strip() for line in open(conf.stop_words_path, encoding='utf-8').readlines()]

    # ============================================================
    # 4. 特征工程 - TF-IDF 向量化
    # ============================================================
    tfidf = TfidfVectorizer(
        max_features=10000,
        min_df=5,
        max_df=0.8,
        ngram_range=(1, 2),
        stop_words=stop_words,  # 停用词在这里过滤！
    )

    print("正在计算 TF-IDF 特征...")
    X_train = tfidf.fit_transform(df_train['processed_text'])
    X_val = tfidf.transform(df_val['processed_text'])
    X_test = tfidf.transform(df_test['processed_text'])

    print(f"训练集特征矩阵: {X_train.shape}")
    print(f"验证集特征矩阵: {X_val.shape}")
    print(f"测试集特征矩阵: {X_test.shape}")

    # 提取标签
    y_train = df_train['sentiment_encoded'].values
    y_val = df_val['sentiment_encoded'].values

    # ============================================================
    # 5. 模型训练 - RandomForest
    # ============================================================
    print("\n" + "=" * 60)
    print("训练 RandomForest 模型...")
    print("=" * 60)

    # 计算类别权重（处理不平衡）
    classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    print(f"类别权重: {class_weight_dict}")

    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight=class_weight_dict,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    rf_model.fit(X_train, y_train)

    # ============================================================
    # 5. 【升级】模型训练 - XGBoost（替换 RandomForest）
    # ============================================================
    import xgboost as xgb
    from sklearn.utils.class_weight import compute_sample_weight

    print("\n" + "=" * 60)
    print("训练 XGBoost 模型...")
    print("=" * 60)

    # --- 计算样本权重（处理类别不平衡） ---
    # 注意：XGBoost 的 fit 方法接受 sample_weight 参数，而不是 class_weight 字典
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
    print(f"样本权重计算完成，权重范围: {sample_weights.min():.2f} ~ {sample_weights.max():.2f}")

    # --- XGBoost 模型参数（针对稀疏文本特征的经典配置） ---
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,  # 树的数量
        max_depth=6,  # 树深度（6~8 最适合稀疏高维数据，太深容易过拟合）
        learning_rate=0.1,  # 学习率（步长）
        subsample=0.8,  # 每棵树随机采样 80% 的样本（防止过拟合）
        colsample_bytree=0.8,  # 每棵树随机采样 80% 的特征（防止过拟合）
        reg_alpha=0.1,  # L1 正则化（让权重稀疏，适合高维 TF-IDF）
        reg_lambda=1.0,  # L2 正则化（平滑权重）
        min_child_weight=3,  # 叶子节点最小样本权重和（类似 RandomForest 的 min_samples_leaf）
        tree_method='hist',  # 使用直方图加速算法（处理大数据极快）
        random_state=42,
        n_jobs=-1,
        verbosity=0  # 静默训练，不打印多余日志
    )

    # --- 训练模型（传入 sample_weight） ---
    xgb_model.fit(
        X_train,  # 你的 TF-IDF 训练特征
        y_train,  # 标签
        sample_weight=sample_weights  # 这就是 XGBoost 处理不平衡的方式！
    )

    print("✅ XGBoost 模型训练完成！")

    # ============================================================
    # 6. 验证集评估
    # ============================================================
    # y_val_pred = rf_model.predict(X_val)
    y_val_pred = xgb_model.predict(X_val)

    print("\n" + "=" * 60)
    print("验证集评估结果")
    print("=" * 60)
    print(f"准确率 (Accuracy): {accuracy_score(y_val, y_val_pred):.4f}")
    print(f"宏平均F1 (Macro F1): {f1_score(y_val, y_val_pred, average='macro'):.4f}")
    print(f"加权平均F1 (Weighted F1): {f1_score(y_val, y_val_pred, average='weighted'):.4f}")

    print("\n详细分类报告:")
    print(classification_report(
        y_val,
        y_val_pred,
        labels=list(range(len(le.classes_))),  # 全部数字标签 0,1,2,3,4,5
        target_names=le.classes_,
        digits=4
    ))

    # ============================================================
    # 7. 测试集预测 + 保存结果
    # ============================================================
    print("\n" + "=" * 60)
    print("测试集预测...")
    print("=" * 60)

    # y_test_pred = rf_model.predict(X_test)
    y_test_pred = xgb_model.predict(X_test)
    df_test['predicted_sentiment'] = le.inverse_transform(y_test_pred)

    # 如果测试集有真实标签，计算分数
    if df_test['sentiment_encoded'].notna().any():
        y_test_true = df_test['sentiment_encoded'].values
        print(f"\n测试集准确率: {accuracy_score(y_test_true, y_test_pred):.4f}")
        print(f"测试集 Macro F1: {f1_score(y_test_true, y_test_pred, average='macro'):.4f}")

        print("\n详细分类报告:")
        print(classification_report(
            y_test_true,
            y_test_pred,
            labels=list(range(len(le.classes_))),  # 全部数字标签 0,1,2,3,4,5
            target_names=le.classes_,
            digits=4
        ))

    # 保存提交文件
    df_test[['newscode', 'ins_name', 'predicted_sentiment']].to_csv(
        conf.submission_predictions,
        index=False,
        encoding='utf-8-sig'
    )
    print("\n预测结果已保存至 submission_predictions.csv")

    # ============================================================
    # 8. 保存模型组件（便于部署）
    # ============================================================
    with open(conf.tfidf_model_save_path, 'wb') as f:
        pickle.dump(tfidf, f)

    # rf
    with open(conf.rf_model_save_path, 'wb') as f:
        pickle.dump(rf_model, f)
    # xgb
    with open(conf.xgb_model_save_path, 'wb') as f:
        pickle.dump(xgb_model, f)

    with open(conf.label_encoder_save_path, 'wb') as f:
        pickle.dump(le, f)

    print("\n模型组件已保存：")
    print("  - tfidf_vectorizer.pkl")
    print("  - random_forest_model.pkl")
    print("  - label_encoder.pkl")


if __name__ == '__main__':
    # model2train()
    model2_train()
