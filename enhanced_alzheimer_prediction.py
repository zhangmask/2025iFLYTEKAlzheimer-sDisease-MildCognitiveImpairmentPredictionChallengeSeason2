import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
import tensorflow as tf
from tensorflow.keras.applications import ResNet50, VGG16, EfficientNetB0
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from skimage.filters import gabor
from skimage import exposure, filters, morphology
import pywt
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance, ImageFilter
import warnings
warnings.filterwarnings('ignore')

class EnhancedAlzheimerPredictor:
    def __init__(self, img_size=(224, 224)):
        self.img_size = img_size
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.feature_selector = None
        
    def advanced_image_preprocessing(self, img_array):
        """
        高级图像预处理
        """
        # 确保图像是uint8格式
        if img_array.dtype != np.uint8:
            img_array = (img_array * 255).astype(np.uint8)
        
        # 1. 直方图均衡化
        img_eq = cv2.equalizeHist(img_array)
        
        # 2. 自适应直方图均衡化 (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img_clahe = clahe.apply(img_array)
        
        # 3. 高斯滤波去噪
        img_denoised = cv2.GaussianBlur(img_array, (3, 3), 0)
        
        # 4. 边缘增强
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        img_sharpened = cv2.filter2D(img_denoised, -1, kernel)
        
        # 5. 形态学操作
        kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        img_opened = cv2.morphologyEx(img_sharpened, cv2.MORPH_OPEN, kernel_morph)
        
        return {
            'original': img_array,
            'equalized': img_eq,
            'clahe': img_clahe,
            'denoised': img_denoised,
            'sharpened': img_sharpened,
            'morphed': img_opened
        }
    
    def extract_hog_features(self, img):
        """
        提取HOG特征
        """
        # 多尺度HOG特征
        hog_features = []
        
        # 不同的HOG参数配置
        hog_configs = [
            {'orientations': 8, 'pixels_per_cell': (8, 8), 'cells_per_block': (2, 2)},
            {'orientations': 9, 'pixels_per_cell': (16, 16), 'cells_per_block': (2, 2)},
            {'orientations': 12, 'pixels_per_cell': (8, 8), 'cells_per_block': (3, 3)}
        ]
        
        for config in hog_configs:
            features = hog(img, **config, feature_vector=True, block_norm='L2-Hys')
            hog_features.extend(features)
        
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
            {'radius': 3, 'n_points': 24}
        ]
        
        for config in lbp_configs:
            lbp = local_binary_pattern(img, config['n_points'], config['radius'], method='uniform')
            hist, _ = np.histogram(lbp.ravel(), bins=config['n_points'] + 2, 
                                range=(0, config['n_points'] + 2))
            hist = hist.astype(float)
            hist /= (hist.sum() + 1e-7)  # 归一化
            lbp_features.extend(hist)
        
        return np.array(lbp_features)
    
    def extract_wavelet_features(self, img):
        """
        提取小波变换特征
        """
        wavelet_features = []
        
        # 不同小波基
        wavelets = ['db4', 'haar', 'bior2.2']
        
        for wavelet in wavelets:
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
                            np.min(subband)
                        ])
                else:
                    wavelet_features.extend([
                        np.mean(coeff),
                        np.std(coeff),
                        np.var(coeff),
                        np.max(coeff),
                        np.min(coeff)
                    ])
        
        return np.array(wavelet_features)
    
    def extract_gabor_features(self, img):
        """
        提取Gabor滤波器特征
        """
        gabor_features = []
        
        # Gabor滤波器参数
        frequencies = [0.1, 0.3, 0.5]
        angles = [0, 45, 90, 135]
        
        for freq in frequencies:
            for angle in angles:
                real, _ = gabor(img, frequency=freq, theta=np.deg2rad(angle))
                
                # 提取统计特征
                gabor_features.extend([
                    np.mean(real),
                    np.std(real),
                    np.var(real),
                    np.max(real),
                    np.min(real)
                ])
        
        return np.array(gabor_features)
    
    def extract_glcm_features(self, img):
        """
        提取灰度共生矩阵特征
        """
        # 确保图像是整数类型
        img_int = (img * 255).astype(np.uint8)
        
        # 计算GLCM
        distances = [1, 2, 3]
        angles = [0, 45, 90, 135]
        
        glcm_features = []
        
        for distance in distances:
            for angle in angles:
                glcm = graycomatrix(img_int, [distance], [np.deg2rad(angle)], 
                                 levels=256, symmetric=True, normed=True)
                
                # 提取纹理特征
                contrast = graycoprops(glcm, 'contrast')[0, 0]
                dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
                homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
                energy = graycoprops(glcm, 'energy')[0, 0]
                correlation = graycoprops(glcm, 'correlation')[0, 0]
                
                glcm_features.extend([contrast, dissimilarity, homogeneity, energy, correlation])
        
        return np.array(glcm_features)
    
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
            
            # 对每种预处理后的图像提取特征
            for img_type, processed_img in processed_imgs.items():
                # 归一化到[0,1]
                if processed_img.dtype == np.uint8:
                    norm_img = processed_img / 255.0
                else:
                    norm_img = processed_img
                
                # 1. 基础统计特征
                feature_vector.extend([
                    np.mean(norm_img),
                    np.std(norm_img),
                    np.var(norm_img),
                    np.min(norm_img),
                    np.max(norm_img),
                    np.median(norm_img),
                    np.percentile(norm_img, 25),
                    np.percentile(norm_img, 75)
                ])
                
                # 2. 直方图特征
                hist = cv2.calcHist([processed_img], [0], None, [32], [0, 256])
                feature_vector.extend(hist.flatten())
            
            # 使用原始图像提取高级特征
            original_img = processed_imgs['original']
            norm_original = original_img / 255.0
            
            # 3. HOG特征
            try:
                hog_features = self.extract_hog_features(norm_original)
                feature_vector.extend(hog_features)
            except:
                feature_vector.extend([0] * 100)  # 填充默认值
            
            # 4. LBP特征
            try:
                lbp_features = self.extract_lbp_features(norm_original)
                feature_vector.extend(lbp_features)
            except:
                feature_vector.extend([0] * 50)  # 填充默认值
            
            # 5. 小波特征
            try:
                wavelet_features = self.extract_wavelet_features(norm_original)
                feature_vector.extend(wavelet_features)
            except:
                feature_vector.extend([0] * 45)  # 填充默认值
            
            # 6. Gabor特征
            try:
                gabor_features = self.extract_gabor_features(norm_original)
                feature_vector.extend(gabor_features)
            except:
                feature_vector.extend([0] * 60)  # 填充默认值
            
            # 7. GLCM特征
            try:
                glcm_features = self.extract_glcm_features(norm_original)
                feature_vector.extend(glcm_features)
            except:
                feature_vector.extend([0] * 60)  # 填充默认值
            
            # 8. 边缘特征
            edges = cv2.Canny(original_img, 50, 150)
            edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
            feature_vector.append(edge_density)
            
            # 9. 形状特征 (矩)
            moments = cv2.moments(original_img)
            hu_moments = cv2.HuMoments(moments).flatten()
            feature_vector.extend(hu_moments)
            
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
        self.feature_selector = SelectKBest(f_classif, k=min(500, X_train_scaled.shape[1]))
        X_train_selected = self.feature_selector.fit_transform(X_train_scaled, y_train_encoded)
        X_val_selected = self.feature_selector.transform(X_val_scaled)
        
        print(f"选择了 {X_train_selected.shape[1]} 个最重要的特征")
        
        # 定义增强的模型
        models = {
            'RandomForest': RandomForestClassifier(
                n_estimators=300, 
                max_depth=15, 
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42, 
                n_jobs=-1
            ),
            'ExtraTrees': ExtraTreesClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=200, 
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            ),
            'SVM_RBF': SVC(
                kernel='rbf', 
                C=10, 
                gamma='scale',
                probability=True, 
                random_state=42
            ),
            'SVM_Linear': SVC(
                kernel='linear',
                C=1,
                probability=True,
                random_state=42
            ),
            'LogisticRegression': LogisticRegression(
                C=1,
                max_iter=1000,
                random_state=42
            )
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\n训练 {name}...")
            
            # 训练模型
            model.fit(X_train_selected, y_train_encoded)
            
            # 预测
            y_pred = model.predict(X_val_selected)
            y_pred_proba = model.predict_proba(X_val_selected)
            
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
        
        # 使用最佳模型进行预测
        predictions = self.best_model.predict(test_features_selected)
        
        # 转换预测结果为标签
        predicted_labels = self.label_encoder.inverse_transform(predictions)
        
        # 创建提交文件
        submission = pd.DataFrame({
            'uuid': uuids,
            'label': predicted_labels
        })
        
        submission = submission.sort_values('uuid')
        submission.to_csv('enhanced_submission.csv', index=False, encoding='utf-8')
        
        print(f"预测完成！生成了 {len(submission)} 个预测结果")
        print(f"预测分布: {submission['label'].value_counts().to_dict()}")
        
        return submission
    
    def run_enhanced_pipeline(self):
        """
        运行增强的机器学习流水线
        """
        print("=" * 80)
        print("阿尔茨海默症轻度认知障碍疾病预测 - 增强版流水线")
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
        print("增强版流水线执行完成！")
        print("提交文件已保存为 enhanced_submission.csv")
        print("="*80)
        
        return submission

if __name__ == "__main__":
    # 设置随机种子
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # 创建增强预测器实例
    predictor = EnhancedAlzheimerPredictor(img_size=(224, 224))
    
    # 运行增强流水线
    submission = predictor.run_enhanced_pipeline()
    
    print("\n增强版预测完成！请查看 enhanced_submission.csv 文件。")