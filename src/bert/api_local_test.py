# api_local_test.py
import requests
import json

url = "http://127.0.0.1:8008/predict"

payload = {
    "title": "喜相逢七次冲击港股IPO 业务经营合规性等受关注",
    "text": "近日，汽车融资租赁服务提供商喜相逢第七次向港交所递交招股书，拟登陆主板。公司此前多次冲击港交所IPO，但均以失败告终。日前，中国证监会要求公司补充材料，包括股权激励、业务经营合规性等问题。",
    "return_proba": True
}

response = requests.post(url, json=payload)
print("Status Code:", response.status_code)
print("Response:", json.dumps(response.json(), indent=2, ensure_ascii=False))