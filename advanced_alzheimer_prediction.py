import os
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, BaggingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, f1_score, make_scorer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.decomposition import PCA
from skimage.feature import local_binary_pattern, hog, graycomatrix, graycoprops
from skimage.filters import gabor
from skimage.measure import regionprops, label
from scipy import ndimage
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

class AdvancedAlzheimerPredictor:
    def __init__(self):
        self.scaler = RobustScaler()  # 使用RobustScaler对异常值更鲁棒
        self.feature_selector = None
        self.pca = PCA(n_components=0.95)  # 保留95%的方差
        self.best_model = None
        self.best_score = 0
        self.models = {}
        self.cv_scores = {}
        
    def preprocess_image(self, image_path, target_size=(128, 128)):
        """高级图像预处理"""
        try:
            # 加载图像
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                return None
                
            # 调整大小
            image = cv2.resize(image, target_size)
            
            # CLAHE (对比度限制自适应直方图均衡化)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            image = clahe.apply(image)
            
            # 双边滤波去噪
            image = cv2.bilateralFilter(image, 9, 75, 75)
            
            # 锐化
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            image = cv2.filter2D(image, -1, kernel)
            
            # 归一化到0-255范围
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
            
            return image.astype(np.uint8)
            
        except Exception as e:
            print(f"处理图像 {image_path} 时出错: {e}")
            return None
    
    def extract_advanced_features(self, image):
        """提取高级特征组合"""
        features = []
        
        # 1. 增强统计特征
        features.extend([
            np.mean(image),
            np.std(image),
            np.median(image),
            np.min(image),
            np.max(image),
            np.percentile(image, 10),
            np.percentile(image, 25),
            np.percentile(image, 75),
            np.percentile(image, 90),
            skew(image.flatten()),
            kurtosis(image.flatten()),
            np.var(image)
        ])
        
        # 2. 多尺度直方图特征
        for bins in [16, 32, 64]:
            hist = cv2.calcHist([image], [0], None, [bins], [0, 256])
            hist = hist.flatten() / np.sum(hist)  # 归一化
            features.extend(hist)
        
        # 3. 多参数LBP特征
        for radius in [1, 2, 3]:
            n_points = 8 * radius
            lbp = local_binary_pattern(image, n_points, radius, method='uniform')
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
            lbp_hist = lbp_hist / np.sum(lbp_hist)  # 归一化
            features.extend(lbp_hist)
        
        # 4. 多方向HOG特征
        hog_features = hog(image, orientations=9, pixels_per_cell=(8, 8),
                          cells_per_block=(2, 2), feature_vector=True)
        features.extend(hog_features[:100])  # 取前100个特征
        
        # 5. 多频率Gabor特征
        gabor_responses = []
        for frequency in [0.05, 0.1, 0.2, 0.3]:
            for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
                gabor_real, _ = gabor(image, frequency=frequency, theta=theta)
                gabor_responses.extend([
                    np.mean(gabor_real),
                    np.std(gabor_real),
                    np.max(gabor_real),
                    np.min(gabor_real)
                ])
        features.extend(gabor_responses)
        
        # 6. GLCM纹理特征
        try:
            # 计算灰度共生矩阵
            glcm = graycomatrix(image, distances=[1, 2], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], 
                               levels=256, symmetric=True, normed=True)
            
            # 提取纹理特征
            contrast = graycoprops(glcm, 'contrast').flatten()
            dissimilarity = graycoprops(glcm, 'dissimilarity').flatten()
            homogeneity = graycoprops(glcm, 'homogeneity').flatten()
            energy = graycoprops(glcm, 'energy').flatten()
            correlation = graycoprops(glcm, 'correlation').flatten()
            
            features.extend(contrast)
            features.extend(dissimilarity)
            features.extend(homogeneity)
            features.extend(energy)
            features.extend(correlation)
        except:
            # 如果GLCM计算失败，添加零特征
            features.extend([0] * 40)
        
        # 7. 边缘和轮廓特征
        edges = cv2.Canny(image, 50, 150)
        edge_density = np.sum(edges > 0) / (image.shape[0] * image.shape[1])
        
        # 查找轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            contour_area = cv2.contourArea(largest_contour)
            contour_perimeter = cv2.arcLength(largest_contour, True)
            contour_compactness = 4 * np.pi * contour_area / (contour_perimeter ** 2) if contour_perimeter > 0 else 0
        else:
            contour_area = 0
            contour_perimeter = 0
            contour_compactness = 0
        
        features.extend([edge_density, contour_area, contour_perimeter, contour_compactness])
        
        # 8. 形状和区域特征
        binary = image > np.mean(image)
        labeled = label(binary)
        props = regionprops(labeled)
        
        if props:
            prop = props[0]
            features.extend([
                prop.area,
                prop.perimeter,
                prop.eccentricity if hasattr(prop, 'eccentricity') else 0,
                prop.solidity if hasattr(prop, 'solidity') else 0,
                prop.extent if hasattr(prop, 'extent') else 0,
                prop.filled_area if hasattr(prop, 'filled_area') else 0
            ])
        else:
            features.extend([0, 0, 0, 0, 0, 0])
        
        # 9. 频域特征
        f_transform = np.fft.fft2(image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.log(np.abs(f_shift) + 1)
        
        features.extend([
            np.mean(magnitude_spectrum),
            np.std(magnitude_spectrum),
            np.max(magnitude_spectrum),
            np.min(magnitude_spectrum)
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
                if i % 100 == 0 and i > 0:
                    print(f"  已处理 {i}/{len(files)} 个文件")
                    
                image_path = os.path.join(class_dir, filename)
                image = self.preprocess_image(image_path)
                
                if image is not None:
                    features = self.extract_advanced_features(image)
                    X.append(features)
                    y.append(class_name)
            
            print(f"  已处理 {len(files)}/{len(files)} 个文件")
        
        print(f"总训练样本数: {len(X)}")
        for class_name, count in class_counts.items():
            print(f"{class_name}: {count}")
        
        return np.array(X), np.array(y)
    
    def optimize_hyperparameters(self, X_train, y_train):
        """超参数优化"""
        print("\n3. 超参数优化...")
        
        # 定义参数网格
        param_grids = {
            'RandomForest': {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'SVM_RBF': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
            },
            'GradientBoosting': {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            },
            'LogisticRegression': {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
        }
        
        # 基础模型
        base_models = {
            'RandomForest': RandomForestClassifier(random_state=42, n_jobs=-1),
            'SVM_RBF': SVC(kernel='rbf', random_state=42, probability=True),
            'GradientBoosting': GradientBoostingClassifier(random_state=42),
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000)
        }
        
        optimized_models = {}
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scorer = make_scorer(f1_score, average='macro')
        
        for name, model in base_models.items():
            print(f"\n优化 {name}...")
            
            # 使用RandomizedSearchCV进行快速搜索
            random_search = RandomizedSearchCV(
                model, param_grids[name], 
                n_iter=20, cv=cv, scoring=scorer,
                random_state=42, n_jobs=-1
            )
            
            random_search.fit(X_train, y_train)
            
            optimized_models[name] = random_search.best_estimator_
            print(f"{name} 最佳参数: {random_search.best_params_}")
            print(f"{name} 最佳CV分数: {random_search.best_score_:.4f}")
        
        return optimized_models
    
    def train_advanced_models(self, X_train, y_train, X_val, y_val):
        """训练高级模型"""
        print("\n4. 训练高级模型...")
        
        # 特征预处理
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # 特征选择 - 使用多种方法
        print("进行特征选择...")
        
        # 方法1: SelectKBest
        selector_kbest = SelectKBest(f_classif, k=min(150, X_train_scaled.shape[1]))
        X_train_kbest = selector_kbest.fit_transform(X_train_scaled, y_train)
        X_val_kbest = selector_kbest.transform(X_val_scaled)
        
        # 方法2: PCA降维
        X_train_pca = self.pca.fit_transform(X_train_scaled)
        X_val_pca = self.pca.transform(X_val_scaled)
        
        print(f"KBest特征数: {X_train_kbest.shape[1]}")
        print(f"PCA特征数: {X_train_pca.shape[1]}")
        
        # 超参数优化
        optimized_models = self.optimize_hyperparameters(X_train_kbest, y_train)
        
        # 训练和评估模型
        feature_sets = {
            'KBest': (X_train_kbest, X_val_kbest),
            'PCA': (X_train_pca, X_val_pca)
        }
        
        best_models = {}
        
        for feature_name, (X_tr, X_va) in feature_sets.items():
            print(f"\n使用 {feature_name} 特征集训练模型...")
            
            for model_name, model in optimized_models.items():
                full_name = f"{model_name}_{feature_name}"
                
                # 训练模型
                model.fit(X_tr, y_train)
                
                # 验证集预测
                y_pred = model.predict(X_va)
                
                # 计算分数
                f1_macro = f1_score(y_val, y_pred, average='macro')
                f1_weighted = f1_score(y_val, y_pred, average='weighted')
                
                # 交叉验证
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                cv_scores = cross_val_score(model, X_tr, y_train, cv=cv, scoring='f1_macro')
                cv_mean = np.mean(cv_scores)
                cv_std = np.std(cv_scores)
                
                print(f"{full_name} - Macro F1: {f1_macro:.4f}, CV: {cv_mean:.4f}±{cv_std:.4f}")
                
                # 保存模型信息
                self.models[full_name] = {
                    'model': model,
                    'f1_macro': f1_macro,
                    'f1_weighted': f1_weighted,
                    'cv_mean': cv_mean,
                    'cv_std': cv_std,
                    'feature_type': feature_name
                }
                
                # 更新最佳模型
                if f1_macro > self.best_score:
                    self.best_score = f1_macro
                    self.best_model = full_name
                    if feature_name == 'KBest':
                        self.feature_selector = selector_kbest
                    else:
                        self.feature_selector = self.pca
        
        # 创建高级集成模型
        self.create_advanced_ensemble(X_train_kbest, y_train, X_val_kbest, y_val)
        
        print(f"\n最佳单模型: {self.best_model} (Macro F1: {self.best_score:.4f})")
    
    def create_advanced_ensemble(self, X_train, y_train, X_val, y_val):
        """创建高级集成模型"""
        print("\n创建高级集成模型...")
        
        # 选择表现最好的几个模型进行集成
        kbest_models = [(name, info) for name, info in self.models.items() 
                       if 'KBest' in name and info['f1_macro'] > 0.4]
        
        if len(kbest_models) >= 2:
            # Voting Classifier
            voting_estimators = [(name.split('_')[0], info['model']) 
                               for name, info in kbest_models[:4]]  # 取前4个模型
            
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
                    'f1_weighted': f1_score(y_val, y_pred_voting, average='weighted'),
                    'feature_type': 'KBest'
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
        feature_type = self.models[self.best_model]['feature_type']
        
        for i, filename in enumerate(test_files):
            if i % 50 == 0:
                print(f"  已处理 {i}/{len(test_files)} 个测试文件")
            
            image_path = os.path.join(test_dir, filename)
            image = self.preprocess_image(image_path)
            
            if image is not None:
                features = self.extract_advanced_features(image)
                features_scaled = self.scaler.transform([features])
                
                if feature_type == 'KBest':
                    features_processed = self.feature_selector.transform(features_scaled)
                else:  # PCA
                    features_processed = self.feature_selector.transform(features_scaled)
                
                pred = best_model.predict(features_processed)[0]
                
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
        """运行完整的高级流水线"""
        print("=" * 80)
        print("阿尔茨海默症轻度认知障碍疾病预测 - 高级流水线")
        print("=" * 80)
        
        # 1. 加载数据
        X, y = self.load_and_process_data(train_dir)
        
        # 2. 划分训练集和验证集
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n训练集: {len(X_train)}, 验证集: {len(X_val)}")
        
        print("\n2. 提取高级特征...")
        print(f"特征维度: {X_train.shape[1]}")
        
        # 3. 训练高级模型
        self.train_advanced_models(X_train, y_train, X_val, y_val)
        
        # 4. 预测测试集
        predictions = self.predict_test_set(test_dir)
        
        print("\n=" * 80)
        print("高级流水线完成!")
        print(f"最佳模型: {self.best_model}")
        print(f"最佳Macro F1 Score: {self.best_score:.4f}")
        print("=" * 80)
        
        return predictions

if __name__ == "__main__":
    # 设置路径
    train_dir = "train/train"
    test_dir = "test/test"
    
    # 创建高级预测器并运行流水线
    predictor = AdvancedAlzheimerPredictor()
    predictions = predictor.run_complete_pipeline(train_dir, test_dir)