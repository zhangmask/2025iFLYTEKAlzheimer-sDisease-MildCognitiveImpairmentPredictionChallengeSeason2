#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阿尔茨海默症轻度认知障碍疾病预测 - 深度学习方法
使用预训练CNN模型进行特征提取和分类
目标: 突破Macro F1 Score 0.7
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import StackingClassifier
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint
import warnings
warnings.filterwarnings('ignore')

# 尝试导入深度学习库
try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    import torchvision.models as models
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch不可用，将使用传统机器学习方法")

# 由于TensorFlow版本兼容性问题，暂时禁用
TF_AVAILABLE = False
print("使用增强的传统机器学习方法和高级集成策略")

def advanced_image_preprocessing(img_path, target_size=(224, 224)):
    """
    高级图像预处理
    """
    try:
        # 读取图像
        img = cv2.imread(img_path)
        if img is None:
            return None
            
        # 转换为RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 调整大小
        img = cv2.resize(img, target_size)
        
        # 直方图均衡化
        img_yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        img = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
        
        # 高斯滤波去噪
        img = cv2.GaussianBlur(img, (3, 3), 0)
        
        # 边缘增强
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        img = cv2.filter2D(img, -1, kernel)
        
        # 归一化到[0,1]
        img = img.astype(np.float32) / 255.0
        
        return img
        
    except Exception as e:
        print(f"处理图像 {img_path} 时出错: {e}")
        return None

def extract_advanced_features(img_path):
    """
    提取高级图像特征（多尺度、多方向、多频域）
    """
    try:
        img = advanced_image_preprocessing(img_path)
        if img is None:
            return None
            
        # 转换为灰度图
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        
        features = []
        
        # 1. 多尺度统计特征
        for scale in [1, 2, 4]:
            if scale > 1:
                scaled_gray = cv2.resize(gray, (gray.shape[1]//scale, gray.shape[0]//scale))
            else:
                scaled_gray = gray
            
            # 基础统计
            features.extend([np.mean(scaled_gray), np.std(scaled_gray), np.var(scaled_gray)])
            features.extend([np.percentile(scaled_gray, q) for q in [10, 25, 50, 75, 90]])
            
            # 熵和偏度
            hist, _ = np.histogram(scaled_gray, bins=256, range=(0, 256))
            hist = hist / np.sum(hist)
            entropy = -np.sum(hist * np.log2(hist + 1e-10))
            features.append(entropy)
        
        # 2. 多方向梯度特征
        for angle in [0, 45, 90, 135]:
            kernel = cv2.getRotationMatrix2D((1, 1), angle, 1)
            grad = cv2.filter2D(gray.astype(np.float32), -1, kernel[:2, :2])
            features.extend([np.mean(np.abs(grad)), np.std(grad)])
        
        # 3. 纹理特征 - LBP
        try:
            from skimage.feature import local_binary_pattern
            for radius in [1, 2, 3]:
                lbp = local_binary_pattern(gray, 8*radius, radius, method='uniform')
                lbp_hist, _ = np.histogram(lbp.ravel(), bins=10)
                features.extend(lbp_hist / np.sum(lbp_hist))
        except:
            # 简单纹理替代
            for kernel_size in [3, 5, 7]:
                kernel = np.ones((kernel_size, kernel_size)) / (kernel_size**2)
                filtered = cv2.filter2D(gray.astype(np.float32), -1, kernel)
                features.extend([np.mean(np.abs(gray - filtered)), np.std(gray - filtered)])
        
        # 4. HOG特征
        try:
            from skimage.feature import hog
            for cell_size in [(8, 8), (16, 16)]:
                hog_features = hog(gray, orientations=9, pixels_per_cell=cell_size, 
                                 cells_per_block=(2, 2), visualize=False)
                features.extend(hog_features[:50])  # 限制特征数量
        except:
            # Sobel梯度替代
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            features.extend([np.mean(magnitude), np.std(magnitude)])
        
        # 5. 频域特征
        try:
            # FFT特征
            fft = np.fft.fft2(gray)
            fft_magnitude = np.abs(fft)
            features.extend([np.mean(fft_magnitude), np.std(fft_magnitude)])
            
            # 低频和高频能量比
            h, w = gray.shape
            center_h, center_w = h//2, w//2
            low_freq = fft_magnitude[center_h-h//4:center_h+h//4, center_w-w//4:center_w+w//4]
            high_freq_energy = np.sum(fft_magnitude) - np.sum(low_freq)
            low_freq_energy = np.sum(low_freq)
            features.append(high_freq_energy / (low_freq_energy + 1e-10))
        except:
            features.extend([0, 0, 0])  # 填充默认值
        
        # 6. 形状特征
        try:
            # 边缘检测
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # 最大轮廓特征
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                perimeter = cv2.arcLength(largest_contour, True)
                features.extend([area, perimeter, area/(perimeter**2 + 1e-10)])
            else:
                features.extend([0, 0, 0])
        except:
            features.extend([0, 0, 0])
        
        return np.array(features)
        
    except Exception as e:
        print(f"提取高级特征时出错 {img_path}: {e}")
        return None

def extract_traditional_features(img_path):
    """
    提取传统图像特征作为备用
    """
    try:
        img = advanced_image_preprocessing(img_path)
        if img is None:
            return None
            
        # 转换为灰度图
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        
        features = []
        
        # 统计特征
        features.extend([np.mean(gray), np.std(gray), np.var(gray)])
        features.extend([np.percentile(gray, q) for q in [25, 50, 75]])
        
        # 直方图特征
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        features.extend(hist.flatten())
        
        # HOG特征
        try:
            from skimage.feature import hog
            hog_features = hog(gray, orientations=9, pixels_per_cell=(8, 8), 
                             cells_per_block=(2, 2), visualize=False)
            features.extend(hog_features[:100])  # 限制特征数量
        except:
            # 简单梯度特征
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            features.extend([np.mean(np.abs(grad_x)), np.mean(np.abs(grad_y))])
        
        # LBP特征
        try:
            from skimage.feature import local_binary_pattern
            lbp = local_binary_pattern(gray, 8, 1, method='uniform')
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=10)
            features.extend(lbp_hist)
        except:
            # 简单纹理特征
            features.extend([np.mean(gray**2), np.mean(np.abs(np.diff(gray.flatten())))])
        
        return np.array(features)
        
    except Exception as e:
        print(f"提取传统特征时出错 {img_path}: {e}")
        return None

def load_and_extract_features(data_dir, use_cnn=True, cnn_model='resnet50'):
    """
    加载数据并提取特征
    """
    X = []
    y = []
    
    classes = ['PMCI', 'SMCI']
    
    for class_idx, class_name in enumerate(classes):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir):
            print(f"警告: 目录 {class_dir} 不存在")
            continue
            
        files = [f for f in os.listdir(class_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        print(f"正在处理 {class_name} 类别，共 {len(files)} 个文件...")
        
        for i, filename in enumerate(files):
            if i % 50 == 0:
                print(f"  已处理 {i}/{len(files)} 个文件")
                
            img_path = os.path.join(class_dir, filename)
            
            # 提取高级特征
            features = extract_advanced_features(img_path)
            if features is not None:
                X.append(features)
                y.append(class_idx)
        
        print(f"  已完成 {class_name} 类别处理")
    
    if len(X) == 0:
        print("错误: 没有成功加载任何训练数据")
        return None, None
    
    return np.array(X), np.array(y)

def find_optimal_threshold(y_true, y_proba):
    """
    寻找最优分类阈值
    """
    thresholds = np.arange(0.1, 0.9, 0.01)
    best_threshold = 0.5
    best_f1 = 0
    
    for threshold in thresholds:
        y_pred = (y_proba[:, 1] >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred, average='macro')
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold, best_f1

def train_ensemble_models(X_train, y_train, X_val, y_val):
    """
    训练高级集成模型
    """
    # 定义基础模型和参数空间
    base_models = {
        'rf1': (RandomForestClassifier(class_weight='balanced', random_state=42), {
            'n_estimators': randint(100, 500),
            'max_depth': randint(5, 20),
            'min_samples_split': randint(2, 10),
            'min_samples_leaf': randint(1, 5)
        }),
        'rf2': (RandomForestClassifier(class_weight='balanced', random_state=43), {
            'n_estimators': randint(150, 400),
            'max_depth': randint(8, 25),
            'min_samples_split': randint(3, 12),
            'min_samples_leaf': randint(2, 6)
        }),
        'et': (ExtraTreesClassifier(class_weight='balanced', random_state=42), {
            'n_estimators': randint(100, 400),
            'max_depth': randint(5, 20),
            'min_samples_split': randint(2, 8)
        }),
        'svm1': (SVC(class_weight='balanced', probability=True, random_state=42), {
            'C': uniform(0.1, 10),
            'gamma': uniform(0.001, 1),
            'kernel': ['rbf', 'poly']
        }),
        'svm2': (SVC(class_weight='balanced', probability=True, random_state=43), {
            'C': uniform(0.5, 20),
            'gamma': uniform(0.01, 2),
            'kernel': ['rbf']
        }),
        'gb1': (GradientBoostingClassifier(random_state=42), {
            'n_estimators': randint(50, 200),
            'max_depth': randint(3, 10),
            'learning_rate': uniform(0.01, 0.3)
        }),
        'gb2': (GradientBoostingClassifier(random_state=43), {
            'n_estimators': randint(80, 300),
            'max_depth': randint(4, 12),
            'learning_rate': uniform(0.05, 0.25)
        }),
        'lr1': (LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42), {
            'C': uniform(0.01, 10),
            'solver': ['liblinear', 'lbfgs']
        }),
        'lr2': (LogisticRegression(class_weight='balanced', max_iter=2000, random_state=43), {
            'C': uniform(0.1, 20),
            'solver': ['liblinear', 'saga']
        }),
        'nb': (GaussianNB(), {}),
        'knn': (KNeighborsClassifier(), {
            'n_neighbors': randint(3, 15),
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        }),
        'ridge': (RidgeClassifier(class_weight='balanced', random_state=42), {
            'alpha': uniform(0.1, 10)
        })
    }
    
    # 训练和优化基础模型
    optimized_models = {}
    model_scores = {}
    
    for name, (model, param_dist) in base_models.items():
        print(f"\n优化 {name}...")
        
        # 跳过RidgeClassifier，因为它没有predict_proba方法
        if name == 'ridge':
            print(f"{name} - 跳过（不支持概率预测）")
            continue
            
        if param_dist:  # 如果有参数需要优化
            search = RandomizedSearchCV(
                model, param_dist, n_iter=20, cv=3, 
                scoring='f1_macro', random_state=42, n_jobs=-1
            )
            search.fit(X_train, y_train)
            best_model = search.best_estimator_
            
            # 评估在验证集上的性能
            y_proba = best_model.predict_proba(X_val)
            threshold, f1 = find_optimal_threshold(y_val, y_proba)
        else:  # 无参数优化的模型
            model.fit(X_train, y_train)
            y_proba = model.predict_proba(X_val)
            threshold, f1 = find_optimal_threshold(y_val, y_proba)
            best_model = model
        
        optimized_models[name] = best_model
        model_scores[name] = f1
        print(f"{name} - 最佳 Macro F1: {f1:.4f}")
    
    # 构建高级集成模型
    print("\n构建高级集成模型...")
    
    # 选择表现最好的模型作为基础学习器
    sorted_models = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)
    top_models = [name for name, score in sorted_models[:8]]  # 选择前8个模型
    
    print(f"选择的基础模型: {top_models}")
    
    # Voting集成
    voting_estimators = [(name, optimized_models[name]) for name in top_models]
    voting_clf = VotingClassifier(estimators=voting_estimators, voting='soft')
    voting_clf.fit(X_train, y_train)
    
    # Stacking集成
    stacking_estimators = [(name, optimized_models[name]) for name in top_models[:6]]
    meta_models = {
        'LogisticRegression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=50, max_depth=5, class_weight='balanced', random_state=42),
        'GradientBoosting': GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
    }
    
    best_ensemble = None
    best_f1 = 0
    best_threshold = 0.5
    
    # 评估Voting集成
    print("\n评估Voting集成...")
    y_proba = voting_clf.predict_proba(X_val)
    threshold, f1 = find_optimal_threshold(y_val, y_proba)
    print(f"Voting集成 - Macro F1: {f1:.4f}")
    
    if f1 > best_f1:
        best_f1 = f1
        best_ensemble = voting_clf
        best_threshold = threshold
    
    # 评估Stacking集成
    for meta_name, meta_model in meta_models.items():
        print(f"\n评估Stacking集成 (元模型: {meta_name})...")
        stacking_clf = StackingClassifier(
            estimators=stacking_estimators,
            final_estimator=meta_model,
            cv=3,
            passthrough=True
        )
        stacking_clf.fit(X_train, y_train)
        
        y_proba = stacking_clf.predict_proba(X_val)
        threshold, f1 = find_optimal_threshold(y_val, y_proba)
        print(f"Stacking_{meta_name} - Macro F1: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_ensemble = stacking_clf
            best_threshold = threshold
    
    return best_ensemble, best_threshold, best_f1, {}

def main():
    print("=" * 80)
    print("阿尔茨海默症轻度认知障碍疾病预测 - 深度学习方法")
    print("=" * 80)
    
    print("使用增强的传统机器学习方法和高级集成策略")
    use_cnn = False
    cnn_model = None
    
    # 1. 加载和预处理训练数据
    print("\n1. 加载和预处理训练数据...")
    train_dir = "train/train"
    X, y = load_and_extract_features(train_dir, use_cnn=use_cnn, cnn_model=cnn_model)
    
    if X is None:
        print("数据加载失败，程序退出")
        return
    
    print(f"总训练样本数: {len(X)}")
    print(f"PMCI: {np.sum(y == 0)}")
    print(f"SMCI: {np.sum(y == 1)}")
    print(f"特征维度: {X.shape[1]}")
    
    # 2. 数据预处理
    print("\n2. 数据预处理...")
    
    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 特征选择
    if X_scaled.shape[1] > 500:
        print("进行特征选择...")
        selector = SelectKBest(score_func=f_classif, k=min(500, X_scaled.shape[1]))
        X_scaled = selector.fit_transform(X_scaled, y)
        print(f"选择的特征数: {X_scaled.shape[1]}")
    
    # 分割训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}")
    
    # 3. 训练模型
    print("\n3. 训练集成模型...")
    best_model, best_threshold, best_f1, results = train_ensemble_models(
        X_train, y_train, X_val, y_val
    )
    
    print(f"\n最佳模型性能: Macro F1 = {best_f1:.4f}, 最优阈值 = {best_threshold:.3f}")
    
    # 4. 概率校准
    print("\n4. 进行概率校准...")
    calibrated_model = CalibratedClassifierCV(best_model, method='isotonic', cv=3)
    calibrated_model.fit(X_train, y_train)
    
    # 评估校准后的模型
    y_proba_cal = calibrated_model.predict_proba(X_val)
    cal_threshold, cal_f1 = find_optimal_threshold(y_val, y_proba_cal)
    print(f"校准后模型 - 最优阈值: {cal_threshold:.3f}, Macro F1: {cal_f1:.4f}")
    
    # 选择更好的模型
    if cal_f1 > best_f1:
        final_model = calibrated_model
        final_threshold = cal_threshold
        final_f1 = cal_f1
        print("使用校准后的模型")
    else:
        final_model = best_model
        final_threshold = best_threshold
        final_f1 = best_f1
        print("使用原始模型")
    
    # 重新训练最终模型在完整训练集上
    print("\n重新训练最终模型在完整训练集上...")
    final_model.fit(X_scaled, y)
    
    # 5. 预测测试集
    print("\n5. 预测测试集...")
    test_dir = "test/test"
    test_files = [f for f in os.listdir(test_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    test_files.sort()
    
    print(f"测试集文件数量: {len(test_files)}")
    
    predictions = []
    
    for i, filename in enumerate(test_files):
        if i % 50 == 0:
            print(f"  已处理 {i}/{len(test_files)} 个测试文件")
            
        img_path = os.path.join(test_dir, filename)
        
        # 提取特征
        features = extract_advanced_features(img_path)
        
        if features is not None:
            # 预处理特征
            features = features.reshape(1, -1)
            features_scaled = scaler.transform(features)
            
            # 特征选择（如果之前进行了特征选择）
            if 'selector' in locals():
                features_scaled = selector.transform(features_scaled)
            
            # 预测
            proba = final_model.predict_proba(features_scaled)[0]
            pred = 1 if proba[1] >= final_threshold else 0
            
            predictions.append({
                'filename': filename,
                'label': 'SMCI' if pred == 1 else 'PMCI'
            })
        else:
            # 如果特征提取失败，使用默认预测
            predictions.append({
                'filename': filename,
                'label': 'PMCI'  # 默认预测
            })
    
    # 6. 保存结果
    print("\n6. 保存预测结果...")
    df = pd.DataFrame(predictions)
    df.to_csv('submission.csv', index=False)
    
    print(f"预测结果已保存到 submission.csv")
    print(f"预测样本数: {len(predictions)}")
    print("预测标签分布:")
    print(df['label'].value_counts())
    
    print("\n" + "=" * 80)
    print("深度学习预测流水线完成!")
    print(f"\n最佳Macro F1 Score: {final_f1:.4f}")
    print(f"最优分类阈值: {final_threshold:.3f}")
    if use_cnn:
        print(f"使用的CNN模型: {cnn_model}")
    print("=" * 80)

if __name__ == "__main__":
    main()