# 定义配置类
class Config:
    # 初始化函数.
    def __init__(self):
        # 配置统一的数据根目录
        self.root_path = r'/Users/mima0000/Desktop/hm-study/code/finchina-sa-project/'
        # 原始数据路径
        self.train_datapath = self.root_path + 'data/raw/train.json'
        self.test_datapath = self.root_path + 'data/raw/test.json'
        # 类别文档
        # self.class_doc_path = self.root_path + "01-data/class.txt"
        # 停用词路径
        self.stop_words_path = self.root_path + "data/stopwords.txt"

        # 处理后的数据路径
        # parquet：
        self.process_train_datapath = self.root_path + "data/processed/rf/train_process.parquet"
        self.process_test_datapath = self.root_path + "data/processed/rf/test_process.parquet"
        self.process_dev_datapath = self.root_path + "data/processed/rf/dev_process.parquet"
        # csv：
        self.process_train_datapath_csv = self.root_path + "data/processed/rf/train_process.csv"
        self.process_test_datapath_csv = self.root_path + "data/processed/rf/test_process.csv"
        self.process_dev_datapath_csv = self.root_path + "data/processed/rf/dev_process.csv"

        # 保存模型路径，*1是自训练模型
        self.rf_model_save_path = self.root_path + r"models/rf/random_forest_model.pkl"
        self.xgb_model_save_path = self.root_path + r"models/rf/xgb_model.pkl"
        self.tfidf_model_save_path = self.root_path + r"models/rf/tfidf_vectorizer.pkl"
        self.label_encoder_save_path = self.root_path + r"models/rf/label_encoder.pkl"
        # 模型预测结果
        self.model_predict_result = self.root_path + r"results/rf/predict_result.parquet"
        # 保存提交文件
        self.submission_predictions = self.root_path + r"results/rf/submission_predictions.csv"


# 测试
if __name__ == '__main__':
    # 测试配置类的功能, 创建配置类的对象.
    config = Config()
    print(config.train_datapath)
