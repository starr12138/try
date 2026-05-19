import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
from imblearn.under_sampling import RandomUnderSampler
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# 加载数据
def load_data():
    """加载训练数据并返回特征和目标变量"""
    # 假设数据在Excel文件中，根据实际情况调整路径
    df = pd.read_csv(r"D:\桌面\平时作业\大二下\py与大数据分析准备答案版\2025-期末大作业\6-数据集\train.csv")
    print(f"数据加载完成，形状: {df.shape}")
    return df

# 数据探索与预处理
def data_exploration_and_preprocessing(df):
    """数据探索、清洗和预处理"""
    # 查看数据基本信息
    print("数据基本信息:")
    df.info()
    
    # 查看目标变量分布
    print("\n目标变量(claim_status)分布:")
    print(df['claim_status'].value_counts(normalize=True))
    
    # 处理缺失值
    missing_values = df.isnull().sum()
    print(f"\n缺失值统计(>0):\n{missing_values[missing_values>0]}")
    # 简单处理：删除缺失值较多的列或填充
    # 假设这里填充数值型为均值，分类型为众数
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].mean(), inplace=True)
    
    # 特征工程
    # 分离特征和目标
    X = df.drop('claim_status', axis=1)
    y = df['claim_status']
    
    # 处理分类变量
    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(exclude=['object']).columns
    
    # 标签编码分类变量
    le = LabelEncoder()
    for col in categorical_cols:
        X[col] = le.fit_transform(X[col])
    
    # 特征标准化
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    return X, y, categorical_cols, numerical_cols

# 处理数据不平衡
def handle_imbalance(X, y):
    """使用SMOTEENN处理数据不平衡问题"""
    print(f"处理前正例比例: {y.mean():.4f}")
    
    # 使用SMOTEENN结合过采样和欠采样
    smote_enn = SMOTEENN(random_state=42)
    X_resampled, y_resampled = smote_enn.fit_resample(X, y)
    
    print(f"处理后正例比例: {y_resampled.mean():.4f}")
    return X_resampled, y_resampled

# 模型训练与评估
def train_and_evaluate_models(X, y):
    """训练多个模型并评估AUC"""
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"训练集形状: {X_train.shape}, 测试集形状: {X_test.shape}")
    
    # 定义模型列表
    models = {
        'RandomForest': RandomForestClassifier(random_state=42),
        'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='auc'),
        'LightGBM': LGBMClassifier(random_state=42),
        'CatBoost': CatBoostClassifier(verbose=0, random_state=42)
    }
    
    # 模型评估结果
    results = {}
    
    # 训练并评估模型
    for name, model in models.items():
        print(f"\n训练 {name} 模型...")
        model.fit(X_train, y_train)
        
        # 预测概率
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # 计算AUC
        auc = roc_auc_score(y_test, y_pred_proba)
        results[name] = auc
        print(f"{name} AUC: {auc:.4f}")
        
        # 绘制ROC曲线
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.4f})')
    
    # 绘制ROC曲线比较
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假正例率')
    plt.ylabel('真正例率')
    plt.title('各模型ROC曲线比较')
    plt.legend(loc="lower right")
    plt.savefig('roc_curves_comparison.png')
    plt.close()
    
    # 返回最佳模型
    best_model_name = max(results, key=results.get)
    best_model = models[best_model_name]
    print(f"\n最佳模型: {best_model_name}, AUC: {results[best_model_name]:.4f}")
    
    return best_model, X_test, y_test, results

# 模型调优
def optimize_model(model, X_train, y_train, X_test, y_test, model_name):
    """对最佳模型进行超参数调优"""
    print(f"\n优化 {model_name} 模型超参数...")
    
    if model_name == 'XGBoost':
        param_grid = {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7],
            'min_child_weight': [1, 3, 5],
            'gamma': [0, 0.1, 0.2],
            'subsample': [0.7, 0.8, 1.0],
            'colsample_bytree': [0.7, 0.8, 1.0]
        }
        
        # 处理XGBoost的标签编码问题
        xgb_model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='auc')
        grid_search = GridSearchCV(xgb_model, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    
    elif model_name == 'LightGBM':
        param_grid = {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [-1, 3, 5, 7],
            'num_leaves': [31, 63, 127],
            'min_child_samples': [20, 50, 100],
            'subsample': [0.7, 0.8, 1.0],
            'colsample_bytree': [0.7, 0.8, 1.0]
        }
        
        lgbm_model = LGBMClassifier(random_state=42)
        grid_search = GridSearchCV(lgbm_model, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    
    elif model_name == 'RandomForest':
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['auto', 'sqrt', 'log2'],
            'bootstrap': [True, False]
        }
        
        rf_model = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(rf_model, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    
    elif model_name == 'CatBoost':
        param_grid = {
            'iterations': [100, 200, 300],
            'learning_rate': [0.01, 0.05, 0.1],
            'depth': [3, 5, 7],
            'l2_leaf_reg': [1, 3, 5],
            'bootstrap_type': ['Bayesian', 'Bernoulli', 'MVS'],
            'od_type': ['Iter', 'IncToDec']
        }
        
        cb_model = CatBoostClassifier(verbose=0, random_state=42)
        grid_search = GridSearchCV(cb_model, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    
    # 执行网格搜索
    grid_search.fit(X_train, y_train)
    
    print(f"最佳参数: {grid_search.best_params_}")
    print(f"最佳交叉验证AUC: {grid_search.best_score_:.4f}")
    
    # 使用最佳参数的模型在测试集上评估
    best_tuned_model = grid_search.best_estimator_
    y_pred_proba = best_tuned_model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"调优后模型AUC: {auc:.4f}")
    
    return best_tuned_model

# 最终模型评估与可视化
def final_evaluation(model, X_test, y_test):
    """最终模型评估与结果可视化"""
    # 预测概率
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # 计算AUC
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\n最终模型AUC: {auc:.4f}")
    
    # 绘制ROC曲线
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC曲线 (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假正例率', fontsize=12)
    plt.ylabel('真正例率', fontsize=12)
    plt.title('最终模型ROC曲线', fontsize=14)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True)
    plt.savefig('final_roc_curve.png')
    plt.close()
    
    # 绘制特征重要性
    if hasattr(model, 'feature_importances_'):
        feature_importance = model.feature_importances_
        features = X_test.columns
        importance_df = pd.DataFrame({
            '特征': features,
            '重要性': feature_importance
        })
        importance_df = importance_df.sort_values('重要性', ascending=False).head(20)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(x='重要性', y='特征', data=importance_df)
        plt.title('特征重要性排名', fontsize=14)
        plt.tight_layout()
        plt.savefig('feature_importance.png')
        plt.close()
        
        return importance_df
    else:
        print("模型没有特征重要性属性，无法绘制特征重要性")
        return None

# 主函数
def main():
    # 1. 加载数据
    df = load_data()
    
    # 2. 数据探索与预处理
    X, y, categorical_cols, numerical_cols = data_exploration_and_preprocessing(df)
    
    # 3. 处理数据不平衡
    X_resampled, y_resampled = handle_imbalance(X, y)
    
    # 4. 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
    )
    
    # 5. 训练并评估模型
    best_model, X_test_original, y_test_original, results = train_and_evaluate_models(X_resampled, y_resampled)
    
    # 6. 模型调优
    model_name = max(results, key=results.get)
    tuned_model = optimize_model(best_model, X_train, y_train, X_test_original, y_test_original, model_name)
    
    # 7. 最终模型评估与可视化
    final_evaluation(tuned_model, X_test_original, y_test_original)
    
    print("\n模型训练与评估完成！")

if __name__ == "__main__":
    main()