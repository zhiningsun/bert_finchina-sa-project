from flask import Flask, request, jsonify
from rf_predict_func import xgb_predict_sentiment
import warnings

warnings.filterwarnings('ignore')

# 创建app
app = Flask(__name__)


@app.route('/health', methods=['GET'])
def health_check():
    """健康检查接口，用于判断服务是否正常运行"""
    return jsonify({'status': 'ok', 'model_loaded': True})


@app.route('/predict', methods=['POST'])
def predict():
    """
    预测接口
    请求体: JSON 格式，包含 'text' 和可选的 'title' 字段
    示例:
        {
            "title": "喜相逢七次冲击港股IPO 业务经营合规性等受关注",
            "text": "近日，汽车融资租赁服务提供商喜相逢第七次向港交所递交招股书..."
        }
    返回:
        {
            "sentiment": "negative",    // 或 "neutral", "positive"
            "proba": {                  // 可选，如果请求中指定 return_proba=true
                "negative": 0.85,
                "neutral": 0.10,
                "positive": 0.05
            }
        }
    """
    try:
        # 1. 获取 JSON 请求数据
        data = request.get_json()
        if not data:
            return jsonify({'error': '请求体必须为 JSON 格式'}), 400

        # 2. 提取参数
        text = data.get('text', '')
        title = data.get('title', '')
        return_proba = data.get('return_proba', False)

        if not text:
            return jsonify({'error': '缺少 "text" 字段'}), 400

        # 3. 调用预测函数
        result = xgb_predict_sentiment(text, title, return_proba=return_proba)

        # 4. 返回结果
        return jsonify(result)

    except Exception as e:
        # 打印错误日志（便于调试）
        print(f"❌ 预测错误: {e}")
        return jsonify({'error': f'预测失败: {str(e)}'}), 500


# 启动服务，测试
if __name__ == '__main__':
    # app.run(host='0.0.0.0', port=8008, debug=True)
    # 参1： IP地址；参2：端口号；参3：代码修改，无需重启，True 不适用于生产环境
    # app.run(host='192.168.43.56', port=8008, debug=True)
    app.run(host='127.0.0.1', port=8008, debug=True)
