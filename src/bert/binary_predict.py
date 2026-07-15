# predict.py
import torch
import re
import jieba
from transformers import BertTokenizer
from model import BertMultiTaskClassifier
from dataset_util import load_encoders
from config import Config

# 加载配置
conf = Config()


def load_model_and_encoders(model_path=conf.model_save_path):
    le_sent, le_warn = load_encoders()
    model = BertMultiTaskClassifier(
        conf.MODEL_NAME,
        num_sentiment_classes=len(le_sent.classes_),
        num_warning_classes=len(le_warn.classes_)
    )
    model.load_state_dict(torch.load(model_path, map_location=conf.DEVICE))
    model.to(conf.DEVICE)
    model.eval()
    tokenizer = BertTokenizer.from_pretrained(conf.MODEL_NAME)
    return model, tokenizer, le_sent, le_warn


def preprocess_single(text, title=''):
    combined = title + '。' + text
    combined = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', combined)
    combined = re.sub(r'\s+', ' ', combined).strip()
    words = jieba.lcut(combined)
    return ' '.join(words)


def predict_sentiment(text, title='', return_proba=False):
    model, tokenizer, le_sent, le_warn = load_model_and_encoders()
    processed = preprocess_single(text, title)
    inputs = tokenizer(processed, truncation=True, padding='max_length',
                       max_length=conf.MAX_LENGTH, return_tensors='pt')
    input_ids = inputs['input_ids'].to(conf.DEVICE)
    attention_mask = inputs['attention_mask'].to(conf.DEVICE)
    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        sent_logits = outputs['sent_logits']
        warn_logits = outputs['warn_logits']
        sent_pred = torch.argmax(sent_logits, dim=1).cpu().numpy()[0]
        warn_pred = torch.argmax(warn_logits, dim=1).cpu().numpy()[0]
        sent_proba = torch.softmax(sent_logits, dim=1).cpu().numpy()[0]
        warn_proba = torch.softmax(warn_logits, dim=1).cpu().numpy()[0]

    sent_label = le_sent.inverse_transform([sent_pred])[0]
    warn_label = le_warn.inverse_transform([warn_pred])[0]
    result = {
        'sentiment': sent_label,          # 'negative' 或 'non_negative'
        'warning_type': warn_label,
        'is_negative': sent_label == 'negative'   # 布尔值，方便业务判断
    }
    if return_proba:
        result['sentiment_proba'] = dict(zip(le_sent.classes_, sent_proba))
        result['warning_proba'] = dict(zip(le_warn.classes_, warn_proba))
    return result


# 批量预测（用于 DataFrame）
def predict_batch(df, text_col='text', title_col='title'):
    model, tokenizer, le_sent, le_warn = load_model_and_encoders()
    results = []
    for idx, row in df.iterrows():
        text = row.get(text_col, '')
        title = row.get(title_col, '')
        processed = preprocess_single(text, title)
        inputs = tokenizer(processed, truncation=True, padding='max_length',
                           max_length=conf.MAX_LENGTH, return_tensors='pt')
        input_ids = inputs['input_ids'].to(conf.DEVICE)
        attention_mask = inputs['attention_mask'].to(conf.DEVICE)
        with torch.no_grad():
            outputs = model(input_ids, attention_mask)
            sent_pred = torch.argmax(outputs['sent_logits'], dim=1).cpu().numpy()[0]
            warn_pred = torch.argmax(outputs['warn_logits'], dim=1).cpu().numpy()[0]
        sent_label = le_sent.inverse_transform([sent_pred])[0]
        warn_label = le_warn.inverse_transform([warn_pred])[0]
        results.append((sent_label, warn_label))
    df['pred_sentiment'] = [r[0] for r in results]
    df['pred_warning'] = [r[1] for r in results]
    return df
