import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
import matplotlib.pyplot as plt
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

class AlzheimerMLPredictor:
    def __init__(self, img_size=(128, 128)):
        self.img_size = img_size
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_selector = SelectKBest(f_classif, k=500)
        self.pca = PCA(n_components=0.95)  # 保留95%的方差
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.best_model_name = ""
        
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
                
                # 转换为numpy数组并归一化
                img_array = np.array(img) / 255.0
                
                images.append(img_array)
                labels.append(label)
                
                if (i + 1) % 50 == 0:
                    print(f"  已处理 {i + 1}/{len(files)} 个文件")
                    
            except Exception as e:
                print(f"处理文件 {filename} 时出错: {e}")
                continue
        
        return np.array(images), np.array(labels)
    
    def extract_comprehensive_features(self, images):
        """
        提取综合图像特征
        """
        print("提取图像特征...")
        features = []
        
        for idx, img in enumerate(images):
            if (idx + 1) % 100 == 0:
                print(f"  已提取 {idx + 1}/{len(images)} 个图像的特征")
                
            # 确保图像是uint8格式
            img_uint8 = (img * 255).astype(np.uint8)
            
            feature_vector = []
            
            # 1. 基础统计特征
            feature_vector.extend([
                np.mean(img),
                np.std(img),
                np.min(img),
                np.max(img),
                np.median(img),
                np.percentile(img, 25),
                np.percentile(img, 75),
                np.var(img),
                np.sum(img),
                np.prod(img.shape)  # 图像面积
            ])
            
            # 2. 直方图特征 (多个bin数)
            for bins in [16, 32, 64]:
                hist = cv2.calcHist([img_uint8], [0], None, [bins], [0, 256])
                feature_vector.extend(hist.flatten())
            
            # 3. 纹理特征 - 灰度共生矩阵 (GLCM) 简化版
            # 计算不同方向的像素对关系
            directions = [(0, 1), (1, 0), (1, 1), (-1, 1)]  # 水平、垂直、对角线
            for dx, dy in directions:
                glcm_features = self.compute_glcm_features(img_uint8, dx, dy)
                feature_vector.extend(glcm_features)
            
            # 4. 局部二值模式 (LBP)
            lbp_features = self.compute_lbp_features(img_uint8)
            feature_vector.extend(lbp_features)
            
            # 5. 边缘特征
            edge_features = self.compute_edge_features(img_uint8)
            feature_vector.extend(edge_features)
            
            # 6. 形状特征
            shape_features = self.compute_shape_features(img_uint8)
            feature_vector.extend(shape_features)
            
            # 7. 频域特征
            freq_features = self.compute_frequency_features(img)
            feature_vector.extend(freq_features)
            
            # 8. 分块统计特征
            block_features = self.compute_block_features(img)
            feature_vector.extend(block_features)
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def compute_glcm_features(self, img, dx, dy):
        """
        计算灰度共生矩阵特征
        """
        h, w = img.shape
        glcm = np.zeros((256, 256))
        
        for i in range(h):
            for j in range(w):
                if 0 <= i + dy < h and 0 <= j + dx < w:
                    glcm[img[i, j], img[i + dy, j + dx]] += 1
        
        # 归一化
        glcm = glcm / (np.sum(glcm) + 1e-8)
        
        # 计算特征
        contrast = np.sum(glcm * np.square(np.arange(256)[:, None] - np.arange(256)))
        energy = np.sum(glcm ** 2)
        homogeneity = np.sum(glcm / (1 + np.abs(np.arange(256)[:, None] - np.arange(256))))
        
        return [contrast, energy, homogeneity]
    
    def compute_lbp_features(self, img):
        """
        计算局部二值模式特征
        """
        h, w = img.shape
        lbp_codes = []
        
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                center = img[i, j]
                code = 0
                
                # 8邻域
                neighbors = [
                    img[i-1, j-1], img[i-1, j], img[i-1, j+1],
                    img[i, j+1], img[i+1, j+1], img[i+1, j],
                    img[i+1, j-1], img[i, j-1]
                ]
                
                for k, neighbor in enumerate(neighbors):
                    if neighbor >= center:
                        code |= (1 << k)
                
                lbp_codes.append(code)
        
        # 计算LBP直方图
        lbp_hist, _ = np.histogram(lbp_codes, bins=32, range=(0, 256))
        return lbp_hist.tolist()
    
    def compute_edge_features(self, img):
        """
        计算边缘特征
        """
        # Sobel边缘检测
        sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Canny边缘检测
        canny = cv2.Canny(img, 50, 150)
        
        # Laplacian边缘检测
        laplacian = cv2.Laplacian(img, cv2.CV_64F)
        
        features = [
            np.mean(sobel_magnitude),
            np.std(sobel_magnitude),
            np.sum(canny > 0) / (canny.shape[0] * canny.shape[1]),  # 边缘密度
            np.mean(laplacian),
            np.std(laplacian)
        ]
        
        return features
    
    def compute_shape_features(self, img):
        """
        计算形状特征
        """
        # 计算矩
        moments = cv2.moments(img)
        
        # Hu矩
        hu_moments = cv2.HuMoments(moments).flatten()
        
        # 中心矩
        features = hu_moments.tolist()
        
        # 添加其他形状特征
        if moments['m00'] != 0:
            features.extend([
                moments['m10'] / moments['m00'],  # 重心x
                moments['m01'] / moments['m00'],  # 重心y
                moments['m20'] / moments['m00'],  # 二阶矩
                moments['m02'] / moments['m00'],
                moments['m11'] / moments['m00']
            ])
        else:
            features.extend([0, 0, 0, 0, 0])
        
        return features
    
    def compute_frequency_features(self, img):
        """
        计算频域特征
        """
        # FFT变换
        f_transform = np.fft.fft2(img)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)
        
        # 频域统计特征
        features = [
            np.mean(magnitude_spectrum),
            np.std(magnitude_spectrum),
            np.max(magnitude_spectrum),
            np.min(magnitude_spectrum)
        ]
        
        # 频域能量分布
        h, w = magnitude_spectrum.shape
        center_h, center_w = h // 2, w // 2
        
        # 低频能量 (中心区域)
        low_freq_region = magnitude_spectrum[center_h-10:center_h+10, center_w-10:center_w+10]
        low_freq_energy = np.sum(low_freq_region)
        
        # 高频能量 (边缘区域)
        high_freq_energy = np.sum(magnitude_spectrum) - low_freq_energy
        
        features.extend([low_freq_energy, high_freq_energy, low_freq_energy / (high_freq_energy + 1e-8)])
        
        return features
    
    def compute_block_features(self, img):
        """
        计算分块统计特征
        """
        h, w = img.shape
        block_h, block_w = h // 4, w // 4
        
        features = []
        
        for i in range(4):
            for j in range(4):
                block = img[i*block_h:(i+1)*block_h, j*block_w:(j+1)*block_w]
                features.extend([
                    np.mean(block),
                    np.std(block),
                    np.max(block) - np.min(block)  # 动态范围
                ])
        
        return features
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """
        训练多个机器学习模型
        """
        print("\n训练机器学习模型...")
        
        # 特征选择
        print("进行特征选择...")
        X_train_selected = self.feature_selector.fit_transform(X_train, y_train)
        X_val_selected = self.feature_selector.transform(X_val)
        
        print(f"特征选择后维度: {X_train_selected.shape[1]}")
        
        # 标准化特征
        X_train_scaled = self.scaler.fit_transform(X_train_selected)
        X_val_scaled = self.scaler.transform(X_val_selected)
        
        # PCA降维
        print("进行PCA降维...")
        X_train_pca = self.pca.fit_transform(X_train_scaled)
        X_val_pca = self.pca.transform(X_val_scaled)
        
        print(f"PCA后维度: {X_train_pca.shape[1]}")
        
        # 编码标签
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)
        
        # 定义模型
        models = {
            'RandomForest': RandomForestClassifier(
                n_estimators=300, 
                max_depth=20, 
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42, 
                n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=200, 
                learning_rate=0.1,
                max_depth=10,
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
            model.fit(X_train_pca, y_train_encoded)
            
            # 预测
            y_pred = model.predict(X_val_pca)
            
            # 计算F1分数
            f1 = f1_score(y_val_encoded, y_pred, average='macro')
            
            print(f"{name} Macro F1 Score: {f1:.4f}")
            
            # 交叉验证
            cv_scores = cross_val_score(model, X_train_pca, y_train_encoded, 
                                      cv=5, scoring='f1_macro')
            print(f"{name} CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            results[name] = {
                'model': model,
                'f1_score': f1,
                'cv_score': cv_scores.mean(),
                'predictions': y_pred
            }
            
            # 更新最佳模型
            if f1 > self.best_score:
                self.best_score = f1
                self.best_model = model
                self.best_model_name = name
        
        # 创建集成模型
        print("\n训练集成模型...")
        ensemble_models = [
            ('rf', models['RandomForest']),
            ('gb', models['GradientBoosting']),
            ('svm', models['SVM_RBF'])
        ]
        
        voting_clf = VotingClassifier(
            estimators=ensemble_models,
            voting='soft'
        )
        
        voting_clf.fit(X_train_pca, y_train_encoded)
        y_pred_ensemble = voting_clf.predict(X_val_pca)
        f1_ensemble = f1_score(y_val_encoded, y_pred_ensemble, average='macro')
        
        print(f"Ensemble Macro F1 Score: {f1_ensemble:.4f}")
        
        results['Ensemble'] = {
            'model': voting_clf,
            'f1_score': f1_ensemble,
            'predictions': y_pred_ensemble
        }
        
        # 更新最佳模型
        if f1_ensemble > self.best_score:
            self.best_score = f1_ensemble
            self.best_model = voting_clf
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
                img_array = np.array(img) / 255.0
                
                test_images.append(img_array)
                uuids.append(int(filename.split('.')[0]))
                
            except Exception as e:
                print(f"处理测试文件 {filename} 时出错: {e}")
                continue
        
        test_images = np.array(test_images)
        
        # 提取特征
        print("提取测试集特征...")
        test_features = self.extract_comprehensive_features(test_images)
        
        # 特征预处理
        test_features_selected = self.feature_selector.transform(test_features)
        test_features_scaled = self.scaler.transform(test_features_selected)
        test_features_pca = self.pca.transform(test_features_scaled)
        
        # 预测
        predictions = self.best_model.predict(test_features_pca)
        
        # 转换预测结果为标签
        predicted_labels = self.label_encoder.inverse_transform(predictions)
        
        # 创建提交文件
        submission = pd.DataFrame({
            'uuid': uuids,
            'label': predicted_labels
        })
        
        submission = submission.sort_values('uuid')
        submission.to_csv('submission.csv', index=False, encoding='utf-8')
        
        print(f"预测完成！生成了 {len(submission)} 个预测结果")
        print(f"预测分布: {submission['label'].value_counts().to_dict()}")
        
        return submission
    
    def run_complete_pipeline(self):
        """
        运行完整的机器学习流水线
        """
        print("=" * 60)
        print("阿尔茨海默症轻度认知障碍疾病预测 - 机器学习流水线")
        print("=" * 60)
        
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
        
        # 3. 提取特征
        print("\n2. 提取综合特征...")
        X_train_features = self.extract_comprehensive_features(X_train)
        X_val_features = self.extract_comprehensive_features(X_val)
        
        print(f"原始特征维度: {X_train_features.shape[1]}")
        
        # 4. 训练模型
        results = self.train_models(X_train_features, y_train, X_val_features, y_val)
        
        # 5. 模型比较
        print("\n" + "="*50)
        print("模型性能比较 (Macro F1 Score):")
        print("="*50)
        for name, result in self.models.items():
            cv_info = f" (CV: {result.get('cv_score', 0):.4f})" if 'cv_score' in result else ""
            print(f"{name}: {result['f1_score']:.4f}{cv_info}")
        
        print(f"\n🏆 最佳模型: {self.best_model_name} (F1: {self.best_score:.4f})")
        
        # 6. 对测试集进行预测
        submission = self.predict_test_set('test/test')
        
        print("\n" + "="*60)
        print("流水线执行完成！")
        print("提交文件已保存为 submission.csv")
        print("="*60)
        
        return submission

if __name__ == "__main__":
    # 设置随机种子
    np.random.seed(42)
    
    # 创建预测器实例
    predictor = AlzheimerMLPredictor(img_size=(128, 128))
    
    # 运行完整流水线
    submission = predictor.run_complete_pipeline()
    
    print("\n预测完成！请查看 submission.csv 文件。")