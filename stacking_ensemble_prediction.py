import os
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.decomposition import PCA
from sklearn.base import BaseEstimator, TransformerMixin
from skimage.feature import local_binary_pattern, hog, graycomatrix, graycoprops
from scipy import ndimage
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

class StackingEnsemblePredictor:
    def __init__(self):
        self.base_models = {}
        self.meta_model = None
        self.best_model = None
        self.best_score = 0
        self.scaler = RobustScaler()
        self.label_encoder = LabelEncoder()
        self.feature_selector = None
        self.pca = None
        
    def preprocess_image(self, img_path, target_size=(256, 256)):
        """高级图像预处理"""
        try:
            # 读取图像
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None
                
            # 调整大小
            img = cv2.resize(img, target_size)
            
            # CLAHE增强对比度
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            img = clahe.apply(img)
            
            # 双边滤波去噪
            img = cv2.bilateralFilter(img, 9, 75, 75)
            
            # 锐化滤波
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            img = cv2.filter2D(img, -1, kernel)
            
            # 归一化
            img = img.astype(np.float32) / 255.0
            
            return img
            
        except Exception as e:
            print(f"处理图像 {img_path} 时出错: {e}")
            return None
    
    def extract_comprehensive_features(self, img):
        """提取全面的图像特征"""
        features = []
        
        try:
            # 转换为uint8格式用于某些特征提取
            img_uint8 = (img * 255).astype(np.uint8)
            
            # 1. 增强统计特征
            features.extend([
                np.mean(img), np.std(img), np.var(img),
                np.min(img), np.max(img), np.median(img),
                np.percentile(img, 10), np.percentile(img, 25),
                np.percentile(img, 75), np.percentile(img, 90),
                skew(img.flatten()), kurtosis(img.flatten())
            ])
            
            # 2. 多尺度直方图特征
            for bins in [16, 32, 64]:
                hist = cv2.calcHist([img_uint8], [0], None, [bins], [0, 256])
                hist = hist.flatten() / np.sum(hist)  # 归一化
                features.extend(hist)
            
            # 3. LBP纹理特征 (多参数)
            for radius in [1, 2, 3]:
                for n_points in [8, 16]:
                    lbp = local_binary_pattern(img, n_points, radius, method='uniform')
                    lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
                    lbp_hist = lbp_hist.astype(float)
                    lbp_hist /= (lbp_hist.sum() + 1e-7)
                    features.extend(lbp_hist)
            
            # 4. HOG特征 (多方向)
            for orientations in [8, 9, 12]:
                hog_features = hog(img, orientations=orientations, pixels_per_cell=(16, 16),
                                 cells_per_block=(2, 2), feature_vector=True)
                # 取前20个最重要的HOG特征
                features.extend(hog_features[:20])
            
            # 5. Gabor滤波器特征
            gabor_responses = []
            for theta in [0, 45, 90, 135]:  # 4个方向
                for frequency in [0.1, 0.3, 0.5]:  # 3个频率
                    kernel = cv2.getGaborKernel((21, 21), 5, np.radians(theta), 
                                              2*np.pi*frequency, 0.5, 0, ktype=cv2.CV_32F)
                    filtered = cv2.filter2D(img, cv2.CV_8UC3, kernel)
                    gabor_responses.extend([np.mean(filtered), np.std(filtered)])
            features.extend(gabor_responses)
            
            # 6. GLCM纹理特征
            distances = [1, 2]
            angles = [0, 45, 90, 135]
            glcm = graycomatrix(img_uint8, distances=distances, angles=np.radians(angles), 
                              levels=256, symmetric=True, normed=True)
            
            # 计算GLCM属性
            for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy']:
                prop_values = graycoprops(glcm, prop)
                features.extend([np.mean(prop_values), np.std(prop_values)])
            
            # 7. 边缘和轮廓特征
            edges = cv2.Canny(img_uint8, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            features.extend([
                np.sum(edges > 0) / edges.size,  # 边缘密度
                len(contours),  # 轮廓数量
                np.mean([cv2.contourArea(c) for c in contours]) if contours else 0,  # 平均轮廓面积
                np.std([cv2.contourArea(c) for c in contours]) if contours else 0   # 轮廓面积标准差
            ])
            
            # 8. 形状和区域特征
            moments = cv2.moments(img_uint8)
            if moments['m00'] != 0:
                cx = int(moments['m10'] / moments['m00'])
                cy = int(moments['m01'] / moments['m00'])
                features.extend([cx/img.shape[1], cy/img.shape[0]])  # 归一化质心
            else:
                features.extend([0.5, 0.5])
            
            # Hu矩
            hu_moments = cv2.HuMoments(moments)
            features.extend(hu_moments.flatten())
            
            # 9. 频域特征
            f_transform = np.fft.fft2(img)
            f_shift = np.fft.fftshift(f_transform)
            magnitude_spectrum = np.log(np.abs(f_shift) + 1)
            
            features.extend([
                np.mean(magnitude_spectrum),
                np.std(magnitude_spectrum),
                np.max(magnitude_spectrum),
                np.min(magnitude_spectrum)
            ])
            
            # 10. 梯度特征
            grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
            grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            features.extend([
                np.mean(grad_magnitude),
                np.std(grad_magnitude),
                np.max(grad_magnitude)
            ])
            
            return np.array(features)
            
        except Exception as e:
            print(f"特征提取出错: {e}")
            return np.zeros(300)  # 预估特征数量
    
    def load_and_preprocess_data(self, train_dir):
        """加载和预处理训练数据"""
        print("1. 加载和预处理训练数据...")
        
        X = []
        y = []
        
        for label in ['PMCI', 'SMCI']:
            label_dir = os.path.join(train_dir, label)
            files = [f for f in os.listdir(label_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
            
            print(f"正在处理 {label} 类别，共 {len(files)} 个文件...")
            
            for i, filename in enumerate(files):
                if i % 50 == 0:
                    print(f"  已处理 {i}/{len(files)} 个文件")
                
                img_path = os.path.join(label_dir, filename)
                img = self.preprocess_image(img_path)
                
                if img is not None:
                    features = self.extract_comprehensive_features(img)
                    X.append(features)
                    y.append(label)
            
            print(f"  已完成 {label} 类别处理")
        
        X = np.array(X)
        
        print(f"总训练样本数: {len(y)}")
        print(f"PMCI: {y.count('PMCI')}")
        print(f"SMCI: {y.count('SMCI')}")
        print(f"特征维度: {X.shape[1]}")
        
        return X, np.array(y)
    
    def create_base_models(self):
        """创建基础模型"""
        base_models = {
            'rf1': RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42),
            'rf2': RandomForestClassifier(n_estimators=300, max_depth=20, min_samples_split=5, random_state=43),
            'et': ExtraTreesClassifier(n_estimators=200, max_depth=15, random_state=44),
            'svm1': SVC(C=10, gamma='scale', kernel='rbf', probability=True, random_state=42),
            'svm2': SVC(C=100, gamma='auto', kernel='poly', probability=True, random_state=43),
            'gb1': GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42),
            'gb2': GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=7, random_state=43),
            'lr1': LogisticRegression(C=1, penalty='l2', random_state=42, max_iter=1000),
            'lr2': LogisticRegression(C=10, penalty='l1', solver='liblinear', random_state=43, max_iter=1000),
            'nb': GaussianNB(),
            'knn': KNeighborsClassifier(n_neighbors=7, weights='distance'),
            'ridge': RidgeClassifier(alpha=1.0, random_state=42)
        }
        return base_models
    
    def train_stacking_ensemble(self, X, y):
        """训练Stacking集成模型"""
        print("\n2. 训练Stacking集成模型...")
        
        # 划分训练集和验证集
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}")
        
        # 标签编码
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)
        
        # 特征缩放
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # 特征选择
        print("进行特征选择...")
        self.feature_selector = SelectKBest(f_classif, k=min(200, X_train_scaled.shape[1]))
        X_train_selected = self.feature_selector.fit_transform(X_train_scaled, y_train_encoded)
        X_val_selected = self.feature_selector.transform(X_val_scaled)
        
        print(f"选择的特征数: {X_train_selected.shape[1]}")
        
        # 创建基础模型
        base_models = self.create_base_models()
        
        # 训练基础模型并生成元特征
        print("\n训练基础模型...")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        # 存储交叉验证预测结果作为元特征
        meta_features_train = np.zeros((X_train_selected.shape[0], len(base_models)))
        meta_features_val = np.zeros((X_val_selected.shape[0], len(base_models)))
        
        for i, (name, model) in enumerate(base_models.items()):
            print(f"训练 {name}...")
            
            # 交叉验证生成训练集的元特征
            cv_predictions = np.zeros(X_train_selected.shape[0])
            for train_idx, val_idx in cv.split(X_train_selected, y_train_encoded):
                X_fold_train, X_fold_val = X_train_selected[train_idx], X_train_selected[val_idx]
                y_fold_train = y_train_encoded[train_idx]
                
                model.fit(X_fold_train, y_fold_train)
                if hasattr(model, 'predict_proba'):
                    cv_predictions[val_idx] = model.predict_proba(X_fold_val)[:, 1]
                else:
                    cv_predictions[val_idx] = model.predict(X_fold_val)
            
            meta_features_train[:, i] = cv_predictions
            
            # 在整个训练集上训练模型，然后预测验证集
            model.fit(X_train_selected, y_train_encoded)
            if hasattr(model, 'predict_proba'):
                meta_features_val[:, i] = model.predict_proba(X_val_selected)[:, 1]
            else:
                meta_features_val[:, i] = model.predict(X_val_selected)
            
            # 评估单个模型
            y_pred = model.predict(X_val_selected)
            f1 = f1_score(y_val_encoded, y_pred, average='macro')
            print(f"{name} - Macro F1: {f1:.4f}")
            
            self.base_models[name] = model
        
        # 训练元模型
        print("\n训练元模型...")
        meta_models = {
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        
        best_meta_score = 0
        best_meta_model = None
        
        for name, meta_model in meta_models.items():
            meta_model.fit(meta_features_train, y_train_encoded)
            meta_pred = meta_model.predict(meta_features_val)
            meta_f1 = f1_score(y_val_encoded, meta_pred, average='macro')
            
            print(f"元模型 {name} - Macro F1: {meta_f1:.4f}")
            
            if meta_f1 > best_meta_score:
                best_meta_score = meta_f1
                best_meta_model = meta_model
                best_meta_name = name
        
        self.meta_model = best_meta_model
        self.best_score = best_meta_score
        
        print(f"\n最佳Stacking模型: {best_meta_name} (Macro F1: {best_meta_score:.4f})")
        
        return X_train_selected, X_val_selected, y_train_encoded, y_val_encoded
    
    def predict_test_set(self, test_dir, output_file='submission.csv'):
        """预测测试集"""
        print("\n3. 预测测试集...")
        
        test_files = []
        for root, dirs, files in os.walk(test_dir):
            for file in files:
                if file.endswith(('.png', '.jpg', '.jpeg')):
                    test_files.append(os.path.join(root, file))
        
        print(f"测试集文件数量: {len(test_files)}")
        
        if len(test_files) == 0:
            print("警告: 未找到测试集文件")
            return
        
        X_test = []
        filenames = []
        
        for i, img_path in enumerate(test_files):
            if i % 50 == 0:
                print(f"  已处理 {i}/{len(test_files)} 个测试文件")
            
            img = self.preprocess_image(img_path)
            if img is not None:
                features = self.extract_comprehensive_features(img)
                X_test.append(features)
                filenames.append(os.path.basename(img_path))
        
        if len(X_test) == 0:
            print("错误: 无法处理任何测试图像")
            return
        
        X_test = np.array(X_test)
        
        # 应用相同的预处理
        X_test_scaled = self.scaler.transform(X_test)
        X_test_selected = self.feature_selector.transform(X_test_scaled)
        
        # 生成元特征
        meta_features_test = np.zeros((X_test_selected.shape[0], len(self.base_models)))
        
        for i, (name, model) in enumerate(self.base_models.items()):
            if hasattr(model, 'predict_proba'):
                meta_features_test[:, i] = model.predict_proba(X_test_selected)[:, 1]
            else:
                meta_features_test[:, i] = model.predict(X_test_selected)
        
        # 元模型预测
        predictions_encoded = self.meta_model.predict(meta_features_test)
        predictions = self.label_encoder.inverse_transform(predictions_encoded)
        
        # 保存结果
        results_df = pd.DataFrame({
            'uuid': [f.split('.')[0] for f in filenames],
            'label': predictions
        })
        
        results_df.to_csv(output_file, index=False)
        print(f"\n预测结果已保存到 {output_file}")
        print(f"预测样本数: {len(results_df)}")
        print(f"预测标签分布:")
        print(results_df['label'].value_counts())
    
    def run_pipeline(self, train_dir='train/train', test_dir='test/test'):
        """运行完整流水线"""
        print("=" * 80)
        print("阿尔茨海默症轻度认知障碍疾病预测 - Stacking集成流水线")
        print("=" * 80)
        
        # 加载和预处理数据
        X, y = self.load_and_preprocess_data(train_dir)
        
        # 训练Stacking集成模型
        self.train_stacking_ensemble(X, y)
        
        # 预测测试集
        self.predict_test_set(test_dir)
        
        print("\n" + "=" * 80)
        print("Stacking集成流水线完成!")
        print(f"最佳Macro F1 Score: {self.best_score:.4f}")
        print("=" * 80)

if __name__ == "__main__":
    predictor = StackingEnsemblePredictor()
    predictor.run_pipeline()