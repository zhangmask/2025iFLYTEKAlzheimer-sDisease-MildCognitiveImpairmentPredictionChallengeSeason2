import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from skimage.feature import hog, local_binary_pattern
from PIL import Image
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

class SimplifiedAlzheimerPredictor:
    def __init__(self, img_size=(128, 128)):
        self.img_size = img_size
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.feature_selector = None
        self.pca = None
        
    def load_and_preprocess_images(self, folder_path, label):
        """
        加载和预处理图像
        """
        images = []
        labels = []
        
        files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
        print(f"正在处理 {label} 类别，共 {len(files)} 个文件...")
        
        for i, filename in enumerate(files):
            if (i + 1) % 100 == 0:
                print(f"  已处理 {i + 1}/{len(files)} 个文件")
                
            try:
                file_path = os.path.join(folder_path, filename)
                
                # 读取图像
                img = Image.open(file_path)
                if img.mode != 'L':
                    img = img.convert('L')
                img = img.resize(self.img_size)
                img_array = np.array(img)
                
                # 归一化
                img_array = img_array / 255.0
                
                images.append(img_array)
                labels.append(label)
                
            except Exception as e:
                print(f"处理文件 {filename} 时出错: {e}")
                continue
        
        return np.array(images), np.array(labels)
    
    def extract_basic_features(self, img):
        """
        提取基础特征
        """
        features = []
        
        # 确保图像是正确的格式
        if img.max() <= 1:
            img_uint8 = (img * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        
        # 1. 统计特征
        features.extend([
            np.mean(img),
            np.std(img),
            np.var(img),
            np.min(img),
            np.max(img),
            np.median(img),
            np.percentile(img, 25),
            np.percentile(img, 75),
            skew(img.flatten()),
            kurtosis(img.flatten())
        ])
        
        # 2. 直方图特征
        hist = cv2.calcHist([img_uint8], [0], None, [16], [0, 256])
        hist_normalized = hist.flatten() / (hist.sum() + 1e-7)
        features.extend(hist_normalized)
        
        # 3. 简化的HOG特征
        try:
            hog_features = hog(img, orientations=8, pixels_per_cell=(16, 16), 
                             cells_per_block=(2, 2), feature_vector=True)
            # 只取前50个特征以减少计算量
            features.extend(hog_features[:50] if len(hog_features) >= 50 else hog_features)
        except:
            features.extend([0] * 50)
        
        # 4. 简化的LBP特征
        try:
            lbp = local_binary_pattern(img, 8, 1, method='uniform')
            hist_lbp, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
            hist_lbp = hist_lbp.astype(float)
            hist_lbp /= (hist_lbp.sum() + 1e-7)
            features.extend(hist_lbp)
        except:
            features.extend([0] * 10)
        
        # 5. 边缘特征
        try:
            edges = cv2.Canny(img_uint8, 50, 150)
            edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
            features.append(edge_density)
        except:
            features.append(0)
        
        return np.array(features)
    
    def extract_features_batch(self, images):
        """
        批量提取特征
        """
        print("提取特征...")
        all_features = []
        
        for i, img in enumerate(images):
            if (i + 1) % 50 == 0:
                print(f"  已处理 {i + 1}/{len(images)} 个图像")
            
            features = self.extract_basic_features(img)
            all_features.append(features)
        
        return np.array(all_features)
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """
        训练多个模型
        """
        print("\n3. 训练模型...")
        
        # 编码标签
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)
        
        # 标准化特征
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # 特征选择
        print("进行特征选择...")
        self.feature_selector = SelectKBest(f_classif, k=min(200, X_train_scaled.shape[1]))
        X_train_selected = self.feature_selector.fit_transform(X_train_scaled, y_train_encoded)
        X_val_selected = self.feature_selector.transform(X_val_scaled)
        
        # PCA降维
        print("进行PCA降维...")
        n_components = min(50, X_train_selected.shape[1], X_train_selected.shape[0] - 1)
        self.pca = PCA(n_components=n_components, random_state=42)
        X_train_pca = self.pca.fit_transform(X_train_selected)
        X_val_pca = self.pca.transform(X_val_selected)
        
        print(f"最终特征维度: {X_train_pca.shape[1]}")
        
        # 定义模型
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42),
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\n训练 {name}...")
            
            # 训练模型
            model.fit(X_train_pca, y_train_encoded)
            
            # 预测
            y_pred = model.predict(X_val_pca)
            
            # 计算指标
            f1 = f1_score(y_val_encoded, y_pred, average='macro')
            accuracy = accuracy_score(y_val_encoded, y_pred)
            
            print(f"{name} - Macro F1: {f1:.4f}, Accuracy: {accuracy:.4f}")
            
            results[name] = {
                'model': model,
                'f1_score': f1,
                'accuracy': accuracy
            }
            
            # 更新最佳模型
            if f1 > self.best_score:
                self.best_score = f1
                self.best_model = model
                self.best_model_name = name
        
        # 创建集成模型
        print("\n创建集成模型...")
        ensemble_models = [(name, result['model']) for name, result in results.items()]
        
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
            'accuracy': accuracy_ensemble
        }
        
        # 更新最佳模型
        if f1_ensemble > self.best_score:
            self.best_score = f1_ensemble
            self.best_model = voting_classifier
            self.best_model_name = 'Ensemble'
        
        self.models = results
        return results
    
    def predict_test_set(self, test_folder):
        """
        对测试集进行预测
        """
        print("\n4. 对测试集进行预测...")
        
        # 加载测试图像
        test_files = sorted([f for f in os.listdir(test_folder) if f.endswith('.png')], 
                           key=lambda x: int(x.split('.')[0]))
        
        test_images = []
        uuids = []
        
        print(f"加载 {len(test_files)} 个测试文件...")
        
        for i, filename in enumerate(test_files):
            if (i + 1) % 50 == 0:
                print(f"  已加载 {i + 1}/{len(test_files)} 个文件")
                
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
        test_features = self.extract_features_batch(test_images)
        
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
        submission.to_csv('simplified_submission.csv', index=False, encoding='utf-8')
        
        print(f"预测完成！生成了 {len(submission)} 个预测结果")
        print(f"预测分布: {submission['label'].value_counts().to_dict()}")
        
        return submission
    
    def run_pipeline(self):
        """
        运行简化的机器学习流水线
        """
        print("=" * 80)
        print("阿尔茨海默症轻度认知障碍疾病预测 - 简化ML流水线")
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
        
        # 3. 提取特征
        print("\n2. 提取特征...")
        X_train_features = self.extract_features_batch(X_train)
        X_val_features = self.extract_features_batch(X_val)
        
        print(f"特征维度: {X_train_features.shape[1]}")
        
        # 4. 训练模型
        results = self.train_models(X_train_features, y_train, X_val_features, y_val)
        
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
        print("简化ML流水线执行完成！")
        print("提交文件已保存为 simplified_submission.csv")
        print("="*80)
        
        return submission

if __name__ == "__main__":
    # 设置随机种子
    np.random.seed(42)
    
    # 创建简化预测器实例
    predictor = SimplifiedAlzheimerPredictor(img_size=(128, 128))
    
    # 运行简化流水线
    submission = predictor.run_pipeline()
    
    print("\n简化ML预测完成！请查看 simplified_submission.csv 文件。")