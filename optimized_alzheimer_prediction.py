import os
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from skimage.feature import local_binary_pattern, hog
from skimage.filters import gabor
from skimage.measure import regionprops, label
from scipy import ndimage
import warnings
warnings.filterwarnings('ignore')

class OptimizedAlzheimerPredictor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_selector = SelectKBest(f_classif, k=100)
        self.best_model = None
        self.best_score = 0
        self.models = {}
        
    def preprocess_image(self, image_path, target_size=(128, 128)):
        """优化的图像预处理"""
        try:
            # 加载图像
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                return None
                
            # 调整大小
            image = cv2.resize(image, target_size)
            
            # 直方图均衡化
            image = cv2.equalizeHist(image)
            
            # 高斯滤波去噪
            image = cv2.GaussianBlur(image, (3, 3), 0)
            
            return image
            
        except Exception as e:
            print(f"处理图像 {image_path} 时出错: {e}")
            return None
    
    def extract_optimized_features(self, image):
        """提取优化的特征组合"""
        features = []
        
        # 1. 基础统计特征
        features.extend([
            np.mean(image),
            np.std(image),
            np.median(image),
            np.min(image),
            np.max(image),
            np.percentile(image, 25),
            np.percentile(image, 75)
        ])
        
        # 2. 直方图特征 (减少bins数量)
        hist = cv2.calcHist([image], [0], None, [32], [0, 256])
        features.extend(hist.flatten())
        
        # 3. LBP纹理特征 (优化参数)
        radius = 2
        n_points = 8 * radius
        lbp = local_binary_pattern(image, n_points, radius, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=16, range=(0, 16))
        features.extend(lbp_hist)
        
        # 4. HOG特征 (减少复杂度)
        hog_features = hog(image, orientations=8, pixels_per_cell=(16, 16),
                          cells_per_block=(2, 2), feature_vector=True)
        features.extend(hog_features[:50])  # 只取前50个特征
        
        # 5. 边缘特征
        edges = cv2.Canny(image, 50, 150)
        edge_density = np.sum(edges > 0) / (image.shape[0] * image.shape[1])
        features.append(edge_density)
        
        # 6. 简化的Gabor特征
        gabor_real, _ = gabor(image, frequency=0.1)
        features.extend([
            np.mean(gabor_real),
            np.std(gabor_real),
            np.max(gabor_real),
            np.min(gabor_real)
        ])
        
        # 7. 形状特征
        binary = image > np.mean(image)
        labeled = label(binary)
        props = regionprops(labeled)
        
        if props:
            prop = props[0]
            features.extend([
                prop.area,
                prop.perimeter,
                prop.eccentricity if hasattr(prop, 'eccentricity') else 0,
                prop.solidity if hasattr(prop, 'solidity') else 0
            ])
        else:
            features.extend([0, 0, 0, 0])
        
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
                    features = self.extract_optimized_features(image)
                    X.append(features)
                    y.append(class_name)
            
            print(f"  已处理 {len(files)}/{len(files)} 个文件")
        
        print(f"总训练样本数: {len(X)}")
        for class_name, count in class_counts.items():
            print(f"{class_name}: {count}")
        
        return np.array(X), np.array(y)
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """训练多个优化的模型"""
        print("\n3. 训练优化模型...")
        
        # 特征标准化
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # 特征选择
        X_train_selected = self.feature_selector.fit_transform(X_train_scaled, y_train)
        X_val_selected = self.feature_selector.transform(X_val_scaled)
        
        print(f"选择了 {X_train_selected.shape[1]} 个最重要的特征")
        
        # 定义优化的模型
        models = {
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'SVM_RBF': SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                random_state=42,
                probability=True
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            ),
            'LogisticRegression': LogisticRegression(
                C=1.0,
                random_state=42,
                max_iter=1000
            )
        }
        
        # 训练和评估每个模型
        for name, model in models.items():
            print(f"\n训练 {name}...")
            
            # 训练模型
            model.fit(X_train_selected, y_train)
            
            # 验证集预测
            y_pred = model.predict(X_val_selected)
            
            # 计算F1分数
            f1_macro = f1_score(y_val, y_pred, average='macro')
            f1_weighted = f1_score(y_val, y_pred, average='weighted')
            
            print(f"{name} - Macro F1: {f1_macro:.4f}, Weighted F1: {f1_weighted:.4f}")
            
            # 保存模型和分数
            self.models[name] = {
                'model': model,
                'f1_macro': f1_macro,
                'f1_weighted': f1_weighted
            }
            
            # 更新最佳模型
            if f1_macro > self.best_score:
                self.best_score = f1_macro
                self.best_model = name
        
        print(f"\n最佳模型: {self.best_model} (Macro F1: {self.best_score:.4f})")
        
        # 创建集成模型
        print("\n创建集成模型...")
        voting_models = [(name, info['model']) for name, info in self.models.items()]
        ensemble = VotingClassifier(voting_models, voting='soft')
        ensemble.fit(X_train_selected, y_train)
        
        # 评估集成模型
        y_pred_ensemble = ensemble.predict(X_val_selected)
        f1_ensemble = f1_score(y_val, y_pred_ensemble, average='macro')
        
        print(f"集成模型 - Macro F1: {f1_ensemble:.4f}")
        
        # 如果集成模型更好，使用集成模型
        if f1_ensemble > self.best_score:
            self.models['Ensemble'] = {
                'model': ensemble,
                'f1_macro': f1_ensemble,
                'f1_weighted': f1_score(y_val, y_pred_ensemble, average='weighted')
            }
            self.best_model = 'Ensemble'
            self.best_score = f1_ensemble
            print(f"集成模型成为最佳模型!")
    
    def predict_test_set(self, test_dir, output_file='submission.csv'):
        """预测测试集"""
        print(f"\n4. 预测测试集...")
        
        test_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"测试集文件数量: {len(test_files)}")
        
        if len(test_files) == 0:
            print("警告: 测试集中没有找到图像文件!")
            # 创建空的提交文件
            df = pd.DataFrame(columns=['uuid', 'label'])
            df.to_csv(output_file, index=False)
            return df
        
        predictions = []
        best_model = self.models[self.best_model]['model']
        
        for i, filename in enumerate(test_files):
            if i % 100 == 0:
                print(f"  已处理 {i}/{len(test_files)} 个测试文件")
            
            image_path = os.path.join(test_dir, filename)
            image = self.preprocess_image(image_path)
            
            if image is not None:
                features = self.extract_optimized_features(image)
                features_scaled = self.scaler.transform([features])
                features_selected = self.feature_selector.transform(features_scaled)
                
                pred = best_model.predict(features_selected)[0]
                
                # 提取uuid (文件名去掉扩展名)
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
        """运行完整的优化流水线"""
        print("=" * 80)
        print("阿尔茨海默症轻度认知障碍疾病预测 - 优化流水线")
        print("=" * 80)
        
        # 1. 加载数据
        X, y = self.load_and_process_data(train_dir)
        
        # 2. 划分训练集和验证集
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n训练集: {len(X_train)}, 验证集: {len(X_val)}")
        
        print("\n2. 提取优化特征...")
        print(f"特征维度: {X_train.shape[1]}")
        
        # 3. 训练模型
        self.train_models(X_train, y_train, X_val, y_val)
        
        # 4. 预测测试集
        predictions = self.predict_test_set(test_dir)
        
        print("\n=" * 80)
        print("流水线完成!")
        print(f"最佳模型: {self.best_model}")
        print(f"最佳Macro F1 Score: {self.best_score:.4f}")
        print("=" * 80)
        
        return predictions

if __name__ == "__main__":
    # 设置路径
    train_dir = "train/train"
    test_dir = "test/test"
    
    # 创建预测器并运行流水线
    predictor = OptimizedAlzheimerPredictor()
    predictions = predictor.run_complete_pipeline(train_dir, test_dir)