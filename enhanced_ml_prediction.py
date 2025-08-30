import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler, RobustScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from skimage.filters import gabor
from skimage import exposure, filters, morphology, measure
from skimage.segmentation import slic
import pywt
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

class EnhancedMLAlzheimerPredictor:
    def __init__(self, img_size=(224, 224)):
        self.img_size = img_size
        self.scaler = RobustScaler()  # 使用RobustScaler处理异常值
        self.label_encoder = LabelEncoder()
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.feature_selector = None
        self.pca = None
        
    def advanced_image_preprocessing(self, img_array):
        """
        高级图像预处理
        """
        # 确保图像是uint8格式
        if img_array.dtype != np.uint8:
            img_array = (img_array * 255).astype(np.uint8)
        
        processed_images = {}
        
        # 1. 原始图像
        processed_images['original'] = img_array
        
        # 2. 直方图均衡化
        processed_images['equalized'] = cv2.equalizeHist(img_array)
        
        # 3. 自适应直方图均衡化 (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        processed_images['clahe'] = clahe.apply(img_array)
        
        # 4. 高斯滤波去噪
        processed_images['denoised'] = cv2.GaussianBlur(img_array, (5, 5), 0)
        
        # 5. 双边滤波
        processed_images['bilateral'] = cv2.bilateralFilter(img_array, 9, 75, 75)
        
        # 6. 边缘增强
        kernel_sharpen = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        processed_images['sharpened'] = cv2.filter2D(img_array, -1, kernel_sharpen)
        
        # 7. 形态学操作
        kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        processed_images['opened'] = cv2.morphologyEx(img_array, cv2.MORPH_OPEN, kernel_morph)
        processed_images['closed'] = cv2.morphologyEx(img_array, cv2.MORPH_CLOSE, kernel_morph)
        
        # 8. 拉普拉斯锐化
        laplacian = cv2.Laplacian(img_array, cv2.CV_64F)
        processed_images['laplacian'] = np.uint8(np.absolute(laplacian))
        
        return processed_images
    
    def extract_statistical_features(self, img):
        """
        提取统计特征
        """
        features = []
        
        # 基础统计量
        features.extend([
            np.mean(img),
            np.std(img),
            np.var(img),
            np.min(img),
            np.max(img),
            np.median(img),
            np.percentile(img, 25),
            np.percentile(img, 75),
            np.percentile(img, 10),
            np.percentile(img, 90)
        ])
        
        # 高阶统计量
        features.extend([
            skew(img.flatten()),
            kurtosis(img.flatten()),
            np.ptp(img),  # 峰峰值
            np.sum(img),
            np.prod(img.shape)  # 像素总数
        ])
        
        return features
    
    def extract_hog_features(self, img):
        """
        提取HOG特征
        """
        hog_features = []
        
        # 多尺度HOG特征
        hog_configs = [
            {'orientations': 8, 'pixels_per_cell': (8, 8), 'cells_per_block': (2, 2)},
            {'orientations': 9, 'pixels_per_cell': (16, 16), 'cells_per_block': (2, 2)},
            {'orientations': 12, 'pixels_per_cell': (8, 8), 'cells_per_block': (3, 3)},
            {'orientations': 6, 'pixels_per_cell': (4, 4), 'cells_per_block': (2, 2)}
        ]
        
        for config in hog_configs:
            try:
                features = hog(img, **config, feature_vector=True, block_norm='L2-Hys')
                hog_features.extend(features)
            except:
                # 如果提取失败，填充零值
                hog_features.extend([0] * 100)
        
        return np.array(hog_features)
    
    def extract_lbp_features(self, img):
        """
        提取LBP纹理特征
        """
        lbp_features = []
        
        # 不同半径和邻居数的LBP
        lbp_configs = [
            {'radius': 1, 'n_points': 8},
            {'radius': 2, 'n_points': 16},
            {'radius': 3, 'n_points': 24},
            {'radius': 1, 'n_points': 16},
            {'radius': 2, 'n_points': 8}
        ]
        
        for config in lbp_configs:
            try:
                lbp = local_binary_pattern(img, config['n_points'], config['radius'], method='uniform')
                hist, _ = np.histogram(lbp.ravel(), bins=config['n_points'] + 2, 
                                    range=(0, config['n_points'] + 2))
                hist = hist.astype(float)
                hist /= (hist.sum() + 1e-7)  # 归一化
                lbp_features.extend(hist)
            except:
                lbp_features.extend([0] * (config['n_points'] + 2))
        
        return np.array(lbp_features)
    
    def extract_wavelet_features(self, img):
        """
        提取小波变换特征
        """
        wavelet_features = []
        
        # 不同小波基
        wavelets = ['db4', 'haar', 'bior2.2', 'coif2']
        
        for wavelet in wavelets:
            try:
                # 2级小波分解
                coeffs = pywt.wavedec2(img, wavelet, level=2)
                
                # 提取各子带的统计特征
                for coeff in coeffs:
                    if isinstance(coeff, tuple):
                        for subband in coeff:
                            wavelet_features.extend([
                                np.mean(subband),
                                np.std(subband),
                                np.var(subband),
                                np.max(subband),
                                np.min(subband),
                                np.median(subband),
                                skew(subband.flatten()),
                                kurtosis(subband.flatten())
                            ])
                    else:
                        wavelet_features.extend([
                            np.mean(coeff),
                            np.std(coeff),
                            np.var(coeff),
                            np.max(coeff),
                            np.min(coeff),
                            np.median(coeff),
                            skew(coeff.flatten()),
                            kurtosis(coeff.flatten())
                        ])
            except:
                # 如果提取失败，填充零值
                wavelet_features.extend([0] * 64)
        
        return np.array(wavelet_features)
    
    def extract_gabor_features(self, img):
        """
        提取Gabor滤波器特征
        """
        gabor_features = []
        
        # Gabor滤波器参数
        frequencies = [0.05, 0.1, 0.2, 0.3, 0.4]
        angles = [0, 30, 60, 90, 120, 150]
        
        for freq in frequencies:
            for angle in angles:
                try:
                    real, _ = gabor(img, frequency=freq, theta=np.deg2rad(angle))
                    
                    # 提取统计特征
                    gabor_features.extend([
                        np.mean(real),
                        np.std(real),
                        np.var(real),
                        np.max(real),
                        np.min(real),
                        np.median(real),
                        skew(real.flatten()),
                        kurtosis(real.flatten())
                    ])
                except:
                    gabor_features.extend([0] * 8)
        
        return np.array(gabor_features)
    
    def extract_glcm_features(self, img):
        """
        提取灰度共生矩阵特征
        """
        # 确保图像是整数类型
        img_int = (img * 255).astype(np.uint8) if img.max() <= 1 else img.astype(np.uint8)
        
        # 计算GLCM
        distances = [1, 2, 3, 5]
        angles = [0, 45, 90, 135]
        
        glcm_features = []
        
        for distance in distances:
            for angle in angles:
                try:
                    glcm = graycomatrix(img_int, [distance], [np.deg2rad(angle)], 
                                     levels=256, symmetric=True, normed=True)
                    
                    # 提取纹理特征
                    contrast = graycoprops(glcm, 'contrast')[0, 0]
                    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
                    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
                    energy = graycoprops(glcm, 'energy')[0, 0]
                    correlation = graycoprops(glcm, 'correlation')[0, 0]
                    asm = graycoprops(glcm, 'ASM')[0, 0]
                    
                    glcm_features.extend([contrast, dissimilarity, homogeneity, 
                                        energy, correlation, asm])
                except:
                    glcm_features.extend([0] * 6)
        
        return np.array(glcm_features)
    
    def extract_edge_features(self, img):
        """
        提取边缘特征
        """
        edge_features = []
        
        # Canny边缘检测
        edges_canny = cv2.Canny(img, 50, 150)
        edge_features.append(np.sum(edges_canny > 0) / (edges_canny.shape[0] * edges_canny.shape[1]))
        
        # Sobel边缘检测
        sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        edge_features.extend([
            np.mean(sobel_magnitude),
            np.std(sobel_magnitude),
            np.max(sobel_magnitude)
        ])
        
        # Laplacian边缘检测
        laplacian = cv2.Laplacian(img, cv2.CV_64F)
        edge_features.extend([
            np.mean(np.abs(laplacian)),
            np.std(laplacian),
            np.max(np.abs(laplacian))
        ])
        
        return edge_features
    
    def extract_shape_features(self, img):
        """
        提取形状特征
        """
        shape_features = []
        
        # 图像矩
        moments = cv2.moments(img)
        hu_moments = cv2.HuMoments(moments).flatten()
        shape_features.extend(hu_moments)
        
        # 轮廓特征
        try:
            # 二值化
            _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # 最大轮廓
                max_contour = max(contours, key=cv2.contourArea)
                
                # 轮廓面积
                area = cv2.contourArea(max_contour)
                shape_features.append(area)
                
                # 轮廓周长
                perimeter = cv2.arcLength(max_contour, True)
                shape_features.append(perimeter)
                
                # 圆形度
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    shape_features.append(circularity)
                else:
                    shape_features.append(0)
                
                # 长宽比
                x, y, w, h = cv2.boundingRect(max_contour)
                aspect_ratio = float(w) / h if h > 0 else 0
                shape_features.append(aspect_ratio)
                
                # 凸包面积比
                hull = cv2.convexHull(max_contour)
                hull_area = cv2.contourArea(hull)
                solidity = float(area) / hull_area if hull_area > 0 else 0
                shape_features.append(solidity)
            else:
                shape_features.extend([0] * 5)
        except:
            shape_features.extend([0] * 5)
        
        return shape_features
    
    def extract_comprehensive_features(self, images):
        """
        提取综合特征
        """
        print("提取综合特征...")
        all_features = []
        
        for i, img in enumerate(images):
            if (i + 1) % 50 == 0:
                print(f"  已处理 {i + 1}/{len(images)} 个图像")
            
            # 预处理图像
            processed_imgs = self.advanced_image_preprocessing(img)
            
            feature_vector = []
            
            # 对每种预处理后的图像提取基础特征
            for img_type, processed_img in processed_imgs.items():
                # 归一化到[0,1]
                if processed_img.dtype == np.uint8:
                    norm_img = processed_img / 255.0
                else:
                    norm_img = processed_img
                
                # 1. 统计特征
                stat_features = self.extract_statistical_features(norm_img)
                feature_vector.extend(stat_features)
                
                # 2. 直方图特征
                hist = cv2.calcHist([processed_img], [0], None, [32], [0, 256])
                hist_normalized = hist.flatten() / (hist.sum() + 1e-7)
                feature_vector.extend(hist_normalized)
            
            # 使用原始图像提取高级特征
            original_img = processed_imgs['original']
            norm_original = original_img / 255.0
            
            # 3. HOG特征
            try:
                hog_features = self.extract_hog_features(norm_original)
                feature_vector.extend(hog_features)
            except:
                feature_vector.extend([0] * 400)  # 填充默认值
            
            # 4. LBP特征
            try:
                lbp_features = self.extract_lbp_features(norm_original)
                feature_vector.extend(lbp_features)
            except:
                feature_vector.extend([0] * 100)  # 填充默认值
            
            # 5. 小波特征
            try:
                wavelet_features = self.extract_wavelet_features(norm_original)
                feature_vector.extend(wavelet_features)
            except:
                feature_vector.extend([0] * 256)  # 填充默认值
            
            # 6. Gabor特征
            try:
                gabor_features = self.extract_gabor_features(norm_original)
                feature_vector.extend(gabor_features)
            except:
                feature_vector.extend([0] * 240)  # 填充默认值
            
            # 7. GLCM特征
            try:
                glcm_features = self.extract_glcm_features(norm_original)
                feature_vector.extend(glcm_features)
            except:
                feature_vector.extend([0] * 96)  # 填充默认值
            
            # 8. 边缘特征
            try:
                edge_features = self.extract_edge_features(original_img)
                feature_vector.extend(edge_features)
            except:
                feature_vector.extend([0] * 7)
            
            # 9. 形状特征
            try:
                shape_features = self.extract_shape_features(original_img)
                feature_vector.extend(shape_features)
            except:
                feature_vector.extend([0] * 12)
            
            all_features.append(feature_vector)
        
        return np.array(all_features)
    
    def load_and_preprocess_images(self, folder_path, label):
        """
        加载和预处理图像数据
        """
        images = []
        labels = []
        
        files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
        print(f"正在处理 {label} 类别，共 {len(files)} 个文件...")
        
        for i, filename in enumerate(files):
            try:
                file_path = os.path.join(folder_path, filename)
                
                # 使用PIL读取图像
                img = Image.open(file_path)
                
                # 转换为灰度图
                if img.mode != 'L':
                    img = img.convert('L')
                
                # 调整尺寸
                img = img.resize(self.img_size)
                
                # 转换为numpy数组
                img_array = np.array(img)
                
                images.append(img_array)
                labels.append(label)
                
                if (i + 1) % 100 == 0:
                    print(f"  已处理 {i + 1}/{len(files)} 个文件")
                    
            except Exception as e:
                print(f"处理文件 {filename} 时出错: {e}")
                continue
        
        return np.array(images), np.array(labels)
    
    def hyperparameter_optimization(self, X_train, y_train):
        """
        超参数优化
        """
        print("\n进行超参数优化...")
        
        # 定义参数网格
        param_grids = {
            'RandomForest': {
                'n_estimators': [200, 300, 500],
                'max_depth': [10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'SVM_RBF': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
            },
            'GradientBoosting': {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
        }
        
        base_models = {
            'RandomForest': RandomForestClassifier(random_state=42, n_jobs=-1),
            'SVM_RBF': SVC(kernel='rbf', probability=True, random_state=42),
            'GradientBoosting': GradientBoostingClassifier(random_state=42)
        }
        
        optimized_models = {}
        
        for name, model in base_models.items():
            print(f"  优化 {name}...")
            
            # 使用RandomizedSearchCV进行快速搜索
            random_search = RandomizedSearchCV(
                model, 
                param_grids[name], 
                n_iter=20,  # 减少迭代次数以加快速度
                cv=3,  # 减少交叉验证折数
                scoring='f1_macro',
                n_jobs=-1,
                random_state=42
            )
            
            random_search.fit(X_train, y_train)
            optimized_models[name] = random_search.best_estimator_
            
            print(f"    {name} 最佳参数: {random_search.best_params_}")
            print(f"    {name} 最佳得分: {random_search.best_score_:.4f}")
        
        return optimized_models
    
    def train_enhanced_models(self, X_train, y_train, X_val, y_val):
        """
        训练增强的机器学习模型
        """
        print("\n训练增强的机器学习模型...")
        
        # 标准化特征
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # 编码标签
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)
        
        # 特征选择
        print("进行特征选择...")
        n_features = min(800, X_train_scaled.shape[1])  # 选择更多特征
        self.feature_selector = SelectKBest(f_classif, k=n_features)
        X_train_selected = self.feature_selector.fit_transform(X_train_scaled, y_train_encoded)
        X_val_selected = self.feature_selector.transform(X_val_scaled)
        
        print(f"选择了 {X_train_selected.shape[1]} 个最重要的特征")
        
        # PCA降维（可选）
        print("应用PCA降维...")
        self.pca = PCA(n_components=0.95, random_state=42)  # 保留95%的方差
        X_train_pca = self.pca.fit_transform(X_train_selected)
        X_val_pca = self.pca.transform(X_val_selected)
        
        print(f"PCA后特征维度: {X_train_pca.shape[1]}")
        
        # 超参数优化
        optimized_models = self.hyperparameter_optimization(X_train_pca, y_train_encoded)
        
        # 定义更多模型
        models = {
            'RandomForest_Optimized': optimized_models['RandomForest'],
            'SVM_RBF_Optimized': optimized_models['SVM_RBF'],
            'GradientBoosting_Optimized': optimized_models['GradientBoosting'],
            'ExtraTrees': ExtraTreesClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'AdaBoost': AdaBoostClassifier(
                n_estimators=100,
                learning_rate=1.0,
                random_state=42
            ),
            'KNN': KNeighborsClassifier(
                n_neighbors=5,
                weights='distance'
            ),
            'LogisticRegression': LogisticRegression(
                C=1,
                max_iter=1000,
                random_state=42
            )
        }
        
        results = {}
        
        for name, model in models.items():
            if 'Optimized' not in name:  # 非优化模型需要重新训练
                print(f"\n训练 {name}...")
                model.fit(X_train_pca, y_train_encoded)
            
            # 预测
            y_pred = model.predict(X_val_pca)
            y_pred_proba = model.predict_proba(X_val_pca) if hasattr(model, 'predict_proba') else None
            
            # 计算指标
            f1 = f1_score(y_val_encoded, y_pred, average='macro')
            accuracy = accuracy_score(y_val_encoded, y_pred)
            
            print(f"{name} - Macro F1: {f1:.4f}, Accuracy: {accuracy:.4f}")
            
            results[name] = {
                'model': model,
                'f1_score': f1,
                'accuracy': accuracy,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            # 更新最佳模型
            if f1 > self.best_score:
                self.best_score = f1
                self.best_model = model
                self.best_model_name = name
        
        # 创建集成模型
        print("\n创建集成模型...")
        top_models = sorted(results.items(), key=lambda x: x[1]['f1_score'], reverse=True)[:3]
        
        ensemble_models = []
        for name, result in top_models:
            ensemble_models.append((name, result['model']))
        
        voting_classifier = VotingClassifier(
            estimators=ensemble_models,
            voting='soft'
        )
        
        voting_classifier.fit(X_train_pca, y_train_encoded)
        
        # 评估集成模型
        y_pred_ensemble = voting_classifier.predict(X_val_pca)
        f1_ensemble = f1_score(y_val_encoded, y_pred_ensemble, average='macro')
        accuracy_ensemble = accuracy_score(y_val_encoded, y_pred_ensemble)
        
        print(f"Ensemble Model - Macro F1: {f1_ensemble:.4f}, Accuracy: {accuracy_ensemble:.4f}")
        
        results['Ensemble'] = {
            'model': voting_classifier,
            'f1_score': f1_ensemble,
            'accuracy': accuracy_ensemble,
            'predictions': y_pred_ensemble,
            'probabilities': voting_classifier.predict_proba(X_val_pca)
        }
        
        # 更新最佳模型
        if f1_ensemble > self.best_score:
            self.best_score = f1_ensemble
            self.best_model = voting_classifier
            self.best_model_name = 'Ensemble'
        
        self.models.update(results)
        return results
    
    def predict_test_set(self, test_folder):
        """
        对测试集进行预测
        """
        print("\n对测试集进行预测...")
        
        # 加载测试图像
        test_files = sorted([f for f in os.listdir(test_folder) if f.endswith('.png')], 
                           key=lambda x: int(x.split('.')[0]))
        
        test_images = []
        uuids = []
        
        for filename in test_files:
            try:
                file_path = os.path.join(test_folder, filename)
                
                # 读取和预处理图像
                img = Image.open(file_path)
                if img.mode != 'L':
                    img = img.convert('L')
                img = img.resize(self.img_size)
                img_array = np.array(img)
                
                test_images.append(img_array)
                uuids.append(int(filename.split('.')[0]))
                
            except Exception as e:
                print(f"处理测试文件 {filename} 时出错: {e}")
                continue
        
        test_images = np.array(test_images)
        
        # 提取特征
        test_features = self.extract_comprehensive_features(test_images)
        
        # 标准化特征
        test_features_scaled = self.scaler.transform(test_features)
        
        # 特征选择
        test_features_selected = self.feature_selector.transform(test_features_scaled)
        
        # PCA变换
        test_features_pca = self.pca.transform(test_features_selected)
        
        # 使用最佳模型进行预测
        predictions = self.best_model.predict(test_features_pca)
        
        # 转换预测结果为标签
        predicted_labels = self.label_encoder.inverse_transform(predictions)
        
        # 创建提交文件
        submission = pd.DataFrame({
            'uuid': uuids,
            'label': predicted_labels
        })
        
        submission = submission.sort_values('uuid')
        submission.to_csv('enhanced_ml_submission.csv', index=False, encoding='utf-8')
        
        print(f"预测完成！生成了 {len(submission)} 个预测结果")
        print(f"预测分布: {submission['label'].value_counts().to_dict()}")
        
        return submission
    
    def run_enhanced_pipeline(self):
        """
        运行增强的机器学习流水线
        """
        print("=" * 80)
        print("阿尔茨海默症轻度认知障碍疾病预测 - 增强ML流水线")
        print("=" * 80)
        
        # 1. 加载训练数据
        print("\n1. 加载和预处理训练数据...")
        pmci_images, pmci_labels = self.load_and_preprocess_images('train/train/PMCI', 'PMCI')
        smci_images, smci_labels = self.load_and_preprocess_images('train/train/SMCI', 'SMCI')
        
        # 合并数据
        X = np.concatenate([pmci_images, smci_images])
        y = np.concatenate([pmci_labels, smci_labels])
        
        print(f"总训练样本数: {len(X)}")
        print(f"PMCI: {len(pmci_images)}, SMCI: {len(smci_images)}")
        
        # 2. 划分训练集和验证集
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n训练集: {len(X_train)}, 验证集: {len(X_val)}")
        
        # 3. 提取综合特征
        print("\n2. 提取综合特征...")
        X_train_features = self.extract_comprehensive_features(X_train)
        X_val_features = self.extract_comprehensive_features(X_val)
        
        print(f"特征维度: {X_train_features.shape[1]}")
        
        # 4. 训练增强模型
        enhanced_results = self.train_enhanced_models(
            X_train_features, y_train, X_val_features, y_val
        )
        
        # 5. 模型比较
        print("\n" + "="*50)
        print("模型性能比较 (Macro F1 Score):")
        print("="*50)
        for name, result in self.models.items():
            print(f"{name}: F1={result['f1_score']:.4f}, Acc={result['accuracy']:.4f}")
        
        print(f"\n🏆 最佳模型: {self.best_model_name} (F1: {self.best_score:.4f})")
        
        # 6. 对测试集进行预测
        submission = self.predict_test_set('test/test')
        
        print("\n" + "="*80)
        print("增强ML流水线执行完成！")
        print("提交文件已保存为 enhanced_ml_submission.csv")
        print("="*80)
        
        return submission

if __name__ == "__main__":
    # 设置随机种子
    np.random.seed(42)
    
    # 创建增强预测器实例
    predictor = EnhancedMLAlzheimerPredictor(img_size=(224, 224))
    
    # 运行增强流水线
    submission = predictor.run_enhanced_pipeline()
    
    print("\n增强ML预测完成！请查看 enhanced_ml_submission.csv 文件。")