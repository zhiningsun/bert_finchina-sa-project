# evaluate.py (binary)
import torch
import pandas as pd
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from transformers import BertTokenizer, DataCollatorWithPadding
from dataset_util import load_encoders, MultiTaskDataset
from model import BertMultiTaskClassifier
from collections import Counter
from config import Config

# 加载配置
conf = Config()


def evaluate_on_test(model_path=conf.model_save_path):
    df_test = pd.read_parquet(conf.TEST_EXPLODED)

    # ======== 合并测试集标签 ========
    from data_utils import merge_to_binary
    df_test['sentiment_level'] = df_test['sentiment_level'].apply(merge_to_binary)
    df_test = df_test[df_test['sentiment_level'] != 'unknown']
    # =====================================

    le_sent, le_warn = load_encoders()

    # 处理测试集未见标签
    def safe_transform(encoder, series):
        mapping = {cls: i for i, cls in enumerate(encoder.classes_)}
        def map_label(x):
            x_str = str(x)
            if x_str in mapping:
                return mapping[x_str]
            else:
                return -1   # 表示未知
        return series.apply(map_label)

    df_test['sentiment_encoded'] = safe_transform(le_sent, df_test['sentiment_level'])
    df_test['warning_encoded'] = safe_transform(le_warn, df_test['label_type'].fillna('unknown'))

    tokenizer = BertTokenizer.from_pretrained(conf.MODEL_NAME)
    test_dataset = MultiTaskDataset(
        df_test['processed_text'].tolist(),
        df_test['sentiment_encoded'].tolist(),
        df_test['warning_encoded'].tolist(),
        tokenizer, conf.MAX_LENGTH
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)
    test_loader = DataLoader(test_dataset, batch_size=conf.BATCH_SIZE, shuffle=False, collate_fn=collator)

    model = BertMultiTaskClassifier(
        conf.MODEL_NAME,
        num_sentiment_classes=len(le_sent.classes_),
        num_warning_classes=len(le_warn.classes_)
    ).to(conf.DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=conf.DEVICE))
    model.eval()

    all_sent_preds, all_sent_trues = [], []
    all_warn_preds, all_warn_trues = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(conf.DEVICE)
            attention_mask = batch['attention_mask'].to(conf.DEVICE)
            outputs = model(input_ids, attention_mask)
            sent_preds = torch.argmax(outputs['sent_logits'], dim=1)
            warn_preds = torch.argmax(outputs['warn_logits'], dim=1)
            all_sent_preds.extend(sent_preds.cpu().numpy())
            all_sent_trues.extend(batch['sentiment_label'].cpu().numpy())
            all_warn_preds.extend(warn_preds.cpu().numpy())
            all_warn_trues.extend(batch['warning_label'].cpu().numpy())

    # 情感分类：过滤掉真实标签为 -1 的样本
    sent_valid = [t != -1 for t in all_sent_trues]
    sent_trues = [t for t, v in zip(all_sent_trues, sent_valid) if v]
    sent_preds = [p for p, v in zip(all_sent_preds, sent_valid) if v]
    print("=== Test Set Sentiment Classification (excluding unknown labels) ===")
    print(classification_report(sent_trues, sent_preds, target_names=le_sent.classes_, digits=4))

    # 预警类型：过滤掉真实标签为 -1 的样本
    warn_valid = [t != -1 for t in all_warn_trues]
    unknown_count = len(all_warn_trues) - sum(warn_valid)
    warn_trues = [t for t, v in zip(all_warn_trues, warn_valid) if v]
    warn_preds = [p for p, v in zip(all_warn_preds, warn_valid) if v]
    print(f"Unknown warning types in test set: {unknown_count} samples (skipped in evaluation)")

    # 仅显示高频类型（频率 >= WARNING_TYPE_MIN_FREQ）
    label_counts = Counter(warn_trues)
    freq_labels = [l for l, c in label_counts.items() if c >= conf.WARNING_TYPE_MIN_FREQ]
    y_true_mapped = []
    y_pred_mapped = []
    for true, pred in zip(warn_trues, warn_preds):
        if true in freq_labels:
            y_true_mapped.append(true)
            y_pred_mapped.append(pred if pred in freq_labels else -1)
        else:
            y_true_mapped.append(-1)
            y_pred_mapped.append(-1)
    target_names = [le_warn.classes_[i] for i in freq_labels] + ['other']
    print("=== Test Set Warning Type (frequent types + other) ===")
    print(classification_report(y_true_mapped, y_pred_mapped, target_names=target_names, digits=4, labels=freq_labels + [-1]))


if __name__ == "__main__":
    evaluate_on_test()
