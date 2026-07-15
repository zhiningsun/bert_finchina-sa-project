# api_flask_server.py
from flask import Flask, request, jsonify
from predict import predict_sentiment

app = Flask(__name__)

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

        result = predict_sentiment(text, title, return_proba)
        return jsonify(result)
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8008, debug=False)