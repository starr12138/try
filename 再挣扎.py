import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

def load_data(train_path, test_path):
    """加载训练集和测试集数据"""
    train_df = pd.read_csv(r"D:\桌面\平时作业\大二下\py与大数据分析准备答案版\2025-期末大作业\6-数据集\train.csv")
    test_df = pd.read_csv(r"D:\桌面\平时作业\大二下\py与大数据分析准备答案版\2025-期末大作业\测试集\test_data_202383024.csv")
    
    # 分离特征和目标变量 - 假设目标列名为'target'
    X_train = train_df.drop('claim_status', axis=1)
    y_train = train_df['claim_status']
    X_test = test_df.drop('claim_status', axis=1)  # 测试集可能没有目标变量
    
    return X_train, y_train, X_test

def preprocess_data(X_train, X_test):
    """数据预处理"""
    # 处理缺失值
    X_train.fillna(X_train.median(), inplace=True)
    X_test.fillna(X_train.median(), inplace=True)  # 使用训练集的统计量填充测试集
    
    # 标准化数据
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled

def train_gradient_boosting(X_train, y_train):
    """训练梯度提升树模型"""
    # 定义采样策略
    over = SMOTE(sampling_strategy=0.1, random_state=42)  # 少数类增加到10%
    under = RandomUnderSampler(sampling_strategy=0.5, random_state=42)  # 多数类减少到50%
    
    # 定义Gradient Boosting模型
    gb_model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        min_samples_split=50,
        min_samples_leaf=20,
        subsample=0.8,
        random_state=42
    )
    
    # 创建Pipeline
    pipeline = Pipeline(steps=[
        ('over', over),
        ('under', under),
        ('model', gb_model)
    ])
    
    # 训练模型
    pipeline.fit(X_train, y_train)
    
    # 评估模型
    y_pred_proba = pipeline.predict_proba(X_train)[:, 1]
    auc = roc_auc_score(y_train, y_pred_proba)
    print(f"Gradient Boosting - AUC: {auc:.4f}")
    
    return pipeline

def predict_and_save(model, X_test, output_path):
    """使用模型预测并保存结果"""
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    pd.DataFrame(y_pred_proba, columns=['predicted_probability']).to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")

def main():
    # 文件路径 - 替换为你的实际文件路径
    train_path = r"D:\桌面\平时作业\大二下\py与大数据分析准备答案版\2025-期末大作业\6-数据集\train.csv"  # 训练集文件路径
    test_path = r"D:\桌面\平时作业\大二下\py与大数据分析准备答案版\2025-期末大作业\测试集\test_data_202383024.csv"    # 测试集文件路径
    output_path = 'D:\桌面\平时作业\大二下\py与大数据分析准备答案版\2025-期末大作业\测试集\predictions.csv'  # 预测结果输出路径
    
    # 1. 加载数据
    X_train, y_train, X_test = load_data(train_path, test_path)
    
    # 2. 数据预处理
    X_train_processed, X_test_processed = preprocess_data(X_train, X_test)
    
    # 3. 训练Gradient Boosting模型
    print("Training Gradient Boosting model...")
    model = train_gradient_boosting(X_train_processed, y_train)
    
    # 4. 预测并保存结果
    predict_and_save(model, X_test_processed, output_path)

if __name__ == "__main__":
    main()