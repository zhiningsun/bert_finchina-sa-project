# api_flask_server.py
from flask import Flask, request, jsonify
from predict import _load_model_and_encoders, preprocess_single
import torch
from config import Config

app = Flask(__name__)
conf = Config()

# 启动时一次性加载模型（避免每次请求都从磁盘加载）
print("Loading model and tokenizer...")
model, tokenizer, le_sent, le_warn = _load_model_and_encoders()
print("Model loaded successfully.")


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'Missing JSON body'}), 400

        text = data.get('text', '')
        title = data.get('title', '')
        return_proba = data.get('return_proba', False)

        if not text:
            return jsonify({'error': 'Missing "text" field'}), 400

        # 预处理 + tokenize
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
            'sentiment': sent_label,
            'warning_type': warn_label
        }
        if return_proba:
            result['sentiment_proba'] = dict(zip(le_sent.classes_, sent_proba))
            result['warning_proba'] = dict(zip(le_warn.classes_, warn_proba))

        return jsonify(result)
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8008, debug=False)
