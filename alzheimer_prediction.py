import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

class AlzheimerPredictor:
    def __init__(self, img_size=(128, 128)):
        self.img_size = img_size
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.models = {}
        self.best_model = None
        self.best_score = 0
        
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
    
    def extract_traditional_features(self, images):
        """
        提取传统图像特征
        """
        features = []
        
        for img in images:
            # 确保图像是uint8格式
            img_uint8 = (img * 255).astype(np.uint8)
            
            feature_vector = []
            
            # 1. 统计特征
            feature_vector.extend([
                np.mean(img),
                np.std(img),
                np.min(img),
                np.max(img),
                np.median(img)
            ])
            
            # 2. 直方图特征
            hist = cv2.calcHist([img_uint8], [0], None, [32], [0, 256])
            feature_vector.extend(hist.flatten())
            
            # 3. 纹理特征 (LBP-like)
            # 简化的局部二值模式
            lbp_features = []
            for i in range(1, img.shape[0]-1):
                for j in range(1, img.shape[1]-1):
                    center = img[i, j]
                    code = 0
                    code |= (img[i-1, j-1] > center) << 7
                    code |= (img[i-1, j] > center) << 6
                    code |= (img[i-1, j+1] > center) << 5
                    code |= (img[i, j+1] > center) << 4
                    code |= (img[i+1, j+1] > center) << 3
                    code |= (img[i+1, j] > center) << 2
                    code |= (img[i+1, j-1] > center) << 1
                    code |= (img[i, j-1] > center) << 0
                    lbp_features.append(code)
            
            lbp_hist, _ = np.histogram(lbp_features, bins=16, range=(0, 256))
            feature_vector.extend(lbp_hist)
            
            # 4. 边缘特征
            edges = cv2.Canny(img_uint8, 50, 150)
            edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
            feature_vector.append(edge_density)
            
            # 5. 形状特征 (矩)
            moments = cv2.moments(img_uint8)
            hu_moments = cv2.HuMoments(moments).flatten()
            feature_vector.extend(hu_moments)
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def create_cnn_model(self, input_shape):
        """
        创建CNN模型
        """
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            
            Conv2D(64, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            
            Conv2D(128, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            
            Conv2D(256, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_traditional_models(self, X_train, y_train, X_val, y_val):
        """
        训练传统机器学习模型
        """
        print("\n训练传统机器学习模型...")
        
        # 标准化特征
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # 编码标签
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)
        
        # 定义模型
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\n训练 {name}...")
            
            # 训练模型
            model.fit(X_train_scaled, y_train_encoded)
            
            # 预测
            y_pred = model.predict(X_val_scaled)
            
            # 计算F1分数
            f1 = f1_score(y_val_encoded, y_pred, average='macro')
            
            print(f"{name} Macro F1 Score: {f1:.4f}")
            
            results[name] = {
                'model': model,
                'f1_score': f1,
                'predictions': y_pred
            }
            
            # 更新最佳模型
            if f1 > self.best_score:
                self.best_score = f1
                self.best_model = model
                self.best_model_name = name
        
        self.models.update(results)
        return results
    
    def train_cnn_model(self, X_train, y_train, X_val, y_val):
        """
        训练CNN模型
        """
        print("\n训练CNN模型...")
        
        # 重塑数据为CNN输入格式
        X_train_cnn = X_train.reshape(-1, self.img_size[0], self.img_size[1], 1)
        X_val_cnn = X_val.reshape(-1, self.img_size[0], self.img_size[1], 1)
        
        # 编码标签
        y_train_encoded = self.label_encoder.transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)
        
        # 创建模型
        model = self.create_cnn_model((self.img_size[0], self.img_size[1], 1))
        
        # 数据增强
        datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # 回调函数
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5)
        ]
        
        # 训练模型
        history = model.fit(
            datagen.flow(X_train_cnn, y_train_encoded, batch_size=32),
            epochs=50,
            validation_data=(X_val_cnn, y_val_encoded),
            callbacks=callbacks,
            verbose=1
        )
        
        # 评估模型
        y_pred_proba = model.predict(X_val_cnn)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        
        f1 = f1_score(y_val_encoded, y_pred, average='macro')
        print(f"CNN Macro F1 Score: {f1:.4f}")
        
        # 更新最佳模型
        if f1 > self.best_score:
            self.best_score = f1
            self.best_model = model
            self.best_model_name = 'CNN'
        
        self.models['CNN'] = {
            'model': model,
            'f1_score': f1,
            'history': history
        }
        
        return model, history
    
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
        
        # 根据最佳模型类型进行预测
        if self.best_model_name == 'CNN':
            # CNN预测
            test_images_cnn = test_images.reshape(-1, self.img_size[0], self.img_size[1], 1)
            predictions_proba = self.best_model.predict(test_images_cnn)
            predictions = (predictions_proba > 0.5).astype(int).flatten()
        else:
            # 传统模型预测
            test_features = self.extract_traditional_features(test_images)
            test_features_scaled = self.scaler.transform(test_features)
            predictions = self.best_model.predict(test_features_scaled)
        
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
        print("阿尔茨海默症轻度认知障碍疾病预测 - 完整流水线")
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
        
        # 3. 提取传统特征并训练传统模型
        print("\n2. 提取传统特征...")
        X_train_features = self.extract_traditional_features(X_train)
        X_val_features = self.extract_traditional_features(X_val)
        
        print(f"特征维度: {X_train_features.shape[1]}")
        
        # 训练传统模型
        traditional_results = self.train_traditional_models(
            X_train_features, y_train, X_val_features, y_val
        )
        
        # 4. 训练CNN模型
        cnn_model, cnn_history = self.train_cnn_model(X_train, y_train, X_val, y_val)
        
        # 5. 模型比较
        print("\n" + "="*40)
        print("模型性能比较 (Macro F1 Score):")
        print("="*40)
        for name, result in self.models.items():
            print(f"{name}: {result['f1_score']:.4f}")
        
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
    tf.random.set_seed(42)
    
    # 创建预测器实例
    predictor = AlzheimerPredictor(img_size=(128, 128))
    
    # 运行完整流水线
    submission = predictor.run_complete_pipeline()
    
    print("\n预测完成！请查看 submission.csv 文件。")