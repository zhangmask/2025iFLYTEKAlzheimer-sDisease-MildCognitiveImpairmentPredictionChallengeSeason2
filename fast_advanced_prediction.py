import os
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, f1_score, make_scorer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from skimage.feature import local_binary_pattern, hog
from skimage.filters import gabor
import warnings
warnings.filterwarnings('ignore')

class FastAdvancedAlzheimerPredictor:
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_selector = None
        self.pca = PCA(n_components=0.95)
        self.best_model = None
        self.best_score = 0
        self.models = {}
        
    def preprocess_image(self, image_path, target_size=(64, 64)):
        """快速图像预处理"""
        try:
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                return None
                
            # 调整大小 - 使用较小尺寸加速
            image = cv2.resize(image, target_size)
            
            # CLAHE增强对比度
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
            image = clahe.apply(image)
            
            # 高斯滤波去噪
            image = cv2.GaussianBlur(image, (3, 3), 0)
            
            # 归一化
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
            
            return image.astype(np.uint8)
            
        except Exception as e:
            print(f"处理图像 {image_path} 时出错: {e}")
            return None
    
    def extract_fast_features(self, image):
        """快速特征提取"""
        features = []
        
        # 1. 基础统计特征
        features.extend([
            np.mean(image),
            np.std(image),
            np.median(image),
            np.min(image),
            np.max(image),
            np.percentile(image, 25),
            np.percentile(image, 75),
            np.var(image)
        ])
        
        # 2. 直方图特征 - 减少bins
        hist = cv2.calcHist([image], [0], None, [32], [0, 256])
        hist = hist.flatten() / np.sum(hist)
        features.extend(hist)
        
        # 3. LBP特征 - 单一参数
        lbp = local_binary_pattern(image, 8, 1, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
        lbp_hist = lbp_hist / np.sum(lbp_hist)
        features.extend(lbp_hist)
        
        # 4. HOG特征 - 简化参数
        hog_features = hog(image, orientations=8, pixels_per_cell=(16, 16),
                          cells_per_block=(1, 1), feature_vector=True)
        features.extend(hog_features[:50])  # 只取前50个特征
        
        # 5. Gabor特征 - 减少频率和方向
        gabor_responses = []
        for frequency in [0.1, 0.3]:
            for theta in [0, np.pi/2]:
                gabor_real, _ = gabor(image, frequency=frequency, theta=theta)
                gabor_responses.extend([
                    np.mean(gabor_real),
                    np.std(gabor_real)
                ])
        features.extend(gabor_responses)
        
        # 6. 边缘特征
        edges = cv2.Canny(image, 50, 150)
        edge_density = np.sum(edges > 0) / (image.shape[0] * image.shape[1])
        features.append(edge_density)
        
        # 7. 梯度特征
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        features.extend([
            np.mean(gradient_magnitude),
            np.std(gradient_magnitude),
            np.max(gradient_magnitude)
        ])
        
        return np.array(features)
    
    def load_and_process_data(self, train_dir):
        """加载和处理训练数据"""
        print("1. 加载和预处理训练数据...")
        
        X, y = [], []
        class_counts = {}
        
        for class_name in ['PMCI', 'SMCI']:
            class_dir = os.path.join(train_dir, class_name)
            if not os.path.exists(class_dir):
                continue
                
            files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            class_counts[class_name] = len(files)
            
            print(f"正在处理 {class_name} 类别，共 {len(files)} 个文件...")
            
            for i, filename in enumerate(files):
                if i % 50 == 0 and i > 0:
                    print(f"  已处理 {i}/{len(files)} 个文件")
                    
                image_path = os.path.join(class_dir, filename)
                image = self.preprocess_image(image_path)
                
                if image is not None:
                    features = self.extract_fast_features(image)
                    X.append(features)
                    y.append(class_name)
            
            print(f"  已完成 {class_name} 类别处理")
        
        print(f"总训练样本数: {len(X)}")
        for class_name, count in class_counts.items():
            print(f"{class_name}: {count}")
        
        return np.array(X), np.array(y)
    
    def optimize_hyperparameters(self, X_train, y_train):
        """快速超参数优化"""
        print("\n3. 快速超参数优化...")
        
        # 简化的参数网格
        param_grids = {
            'RandomForest': {
                'n_estimators': [100, 200],
                'max_depth': [10, 15, None],
                'min_samples_split': [2, 5]
            },
            'SVM': {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 0.01, 0.1]
            },
            'GradientBoosting': {
                'n_estimators': [100, 150],
                'learning_rate': [0.1, 0.2],
                'max_depth': [3, 5]
            },
            'LogisticRegression': {
                'C': [0.1, 1, 10],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear']
            }
        }
        
        base_models = {
            'RandomForest': RandomForestClassifier(random_state=42, n_jobs=-1),
            'SVM': SVC(kernel='rbf', random_state=42, probability=True),
            'GradientBoosting': GradientBoostingClassifier(random_state=42),
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000)
        }
        
        optimized_models = {}
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)  # 减少折数
        scorer = make_scorer(f1_score, average='macro')
        
        for name, model in base_models.items():
            print(f"优化 {name}...")
            
            # 使用RandomizedSearchCV快速搜索
            random_search = RandomizedSearchCV(
                model, param_grids[name], 
                n_iter=10, cv=cv, scoring=scorer,  # 减少迭代次数
                random_state=42, n_jobs=-1
            )
            
            random_search.fit(X_train, y_train)
            
            optimized_models[name] = random_search.best_estimator_
            print(f"{name} 最佳CV分数: {random_search.best_score_:.4f}")
        
        return optimized_models
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """训练模型"""
        print("\n4. 训练模型...")
        
        # 特征预处理
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # 特征选择
        print("进行特征选择...")
        selector = SelectKBest(f_classif, k=min(80, X_train_scaled.shape[1]))
        X_train_selected = selector.fit_transform(X_train_scaled, y_train)
        X_val_selected = selector.transform(X_val_scaled)
        
        print(f"选择的特征数: {X_train_selected.shape[1]}")
        
        # 超参数优化
        optimized_models = self.optimize_hyperparameters(X_train_selected, y_train)
        
        # 训练和评估模型
        for model_name, model in optimized_models.items():
            # 训练模型
            model.fit(X_train_selected, y_train)
            
            # 验证集预测
            y_pred = model.predict(X_val_selected)
            
            # 计算分数
            f1_macro = f1_score(y_val, y_pred, average='macro')
            f1_weighted = f1_score(y_val, y_pred, average='weighted')
            
            # 交叉验证
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X_train_selected, y_train, cv=cv, scoring='f1_macro')
            cv_mean = np.mean(cv_scores)
            cv_std = np.std(cv_scores)
            
            print(f"{model_name} - Macro F1: {f1_macro:.4f}, CV: {cv_mean:.4f}±{cv_std:.4f}")
            
            # 保存模型信息
            self.models[model_name] = {
                'model': model,
                'f1_macro': f1_macro,
                'f1_weighted': f1_weighted,
                'cv_mean': cv_mean,
                'cv_std': cv_std
            }
            
            # 更新最佳模型
            if f1_macro > self.best_score:
                self.best_score = f1_macro
                self.best_model = model_name
                self.feature_selector = selector
        
        # 创建集成模型
        self.create_ensemble(X_train_selected, y_train, X_val_selected, y_val)
        
        print(f"\n最佳模型: {self.best_model} (Macro F1: {self.best_score:.4f})")
    
    def create_ensemble(self, X_train, y_train, X_val, y_val):
        """创建集成模型"""
        print("\n创建集成模型...")
        
        # 选择表现最好的模型进行集成
        good_models = [(name, info) for name, info in self.models.items() 
                      if info['f1_macro'] > 0.4]
        
        if len(good_models) >= 2:
            # Voting Classifier
            voting_estimators = [(name, info['model']) for name, info in good_models[:3]]
            
            voting_clf = VotingClassifier(voting_estimators, voting='soft')
            voting_clf.fit(X_train, y_train)
            
            y_pred_voting = voting_clf.predict(X_val)
            f1_voting = f1_score(y_val, y_pred_voting, average='macro')
            
            print(f"Voting集成 - Macro F1: {f1_voting:.4f}")
            
            # 如果集成模型更好，更新最佳模型
            if f1_voting > self.best_score:
                self.models['VotingEnsemble'] = {
                    'model': voting_clf,
                    'f1_macro': f1_voting,
                    'f1_weighted': f1_score(y_val, y_pred_voting, average='weighted')
                }
                self.best_model = 'VotingEnsemble'
                self.best_score = f1_voting
                print(f"集成模型成为最佳模型!")
    
    def predict_test_set(self, test_dir, output_file='submission.csv'):
        """预测测试集"""
        print(f"\n5. 预测测试集...")
        
        test_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"测试集文件数量: {len(test_files)}")
        
        if len(test_files) == 0:
            print("警告: 测试集中没有找到图像文件!")
            df = pd.DataFrame(columns=['uuid', 'label'])
            df.to_csv(output_file, index=False)
            return df
        
        predictions = []
        best_model = self.models[self.best_model]['model']
        
        for i, filename in enumerate(test_files):
            if i % 50 == 0:
                print(f"  已处理 {i}/{len(test_files)} 个测试文件")
            
            image_path = os.path.join(test_dir, filename)
            image = self.preprocess_image(image_path)
            
            if image is not None:
                features = self.extract_fast_features(image)
                features_scaled = self.scaler.transform([features])
                features_selected = self.feature_selector.transform(features_scaled)
                
                pred = best_model.predict(features_selected)[0]
                
                uuid = os.path.splitext(filename)[0]
                predictions.append({'uuid': uuid, 'label': pred})
        
        print(f"  已处理 {len(test_files)}/{len(test_files)} 个测试文件")
        
        # 保存预测结果
        df = pd.DataFrame(predictions)
        df.to_csv(output_file, index=False)
        print(f"\n预测结果已保存到 {output_file}")
        print(f"预测样本数: {len(df)}")
        
        if len(df) > 0:
            print(f"预测标签分布:")
            print(df['label'].value_counts())
        
        return df
    
    def run_complete_pipeline(self, train_dir, test_dir):
        """运行完整的快速高级流水线"""
        print("=" * 80)
        print("阿尔茨海默症轻度认知障碍疾病预测 - 快速高级流水线")
        print("=" * 80)
        
        # 1. 加载数据
        X, y = self.load_and_process_data(train_dir)
        
        # 2. 划分训练集和验证集
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n训练集: {len(X_train)}, 验证集: {len(X_val)}")
        print(f"特征维度: {X_train.shape[1]}")
        
        # 3. 训练模型
        self.train_models(X_train, y_train, X_val, y_val)
        
        # 4. 预测测试集
        predictions = self.predict_test_set(test_dir)
        
        print("\n=" * 80)
        print("快速高级流水线完成!")
        print(f"最佳模型: {self.best_model}")
        print(f"最佳Macro F1 Score: {self.best_score:.4f}")
        print("=" * 80)
        
        return predictions

if __name__ == "__main__":
    # 设置路径
    train_dir = "train/train"
    test_dir = "test/test"
    
    # 创建快速高级预测器并运行流水线
    predictor = FastAdvancedAlzheimerPredictor()
    predictions = predictor.run_complete_pipeline(train_dir, test_dir)