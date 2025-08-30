import os
import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_curve, precision_recall_curve
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings('ignore')

def advanced_image_preprocessing(image):
    """高级图像预处理"""
    # 转换为灰度图
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # CLAHE (对比度限制自适应直方图均衡化)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    
    # 双边滤波去噪
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
    
    # 锐化
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharpened = cv2.filter2D(denoised, -1, kernel)
    
    # 归一化
    normalized = cv2.normalize(sharpened, None, 0, 255, cv2.NORM_MINMAX)
    
    return normalized

def extract_comprehensive_features(image):
    """提取全面的图像特征"""
    features = []
    
    # 基础统计特征
    features.extend([
        np.mean(image), np.std(image), np.var(image),
        np.min(image), np.max(image), np.median(image),
        np.percentile(image, 25), np.percentile(image, 75)
    ])
    
    # 多尺度直方图特征
    for bins in [16, 32, 64]:
        hist = cv2.calcHist([image], [0], None, [bins], [0, 256])
        features.extend(hist.flatten())
    
    # LBP纹理特征 (简化版本)
    try:
        from skimage.feature import local_binary_pattern
        for radius, n_points in [(1, 8), (2, 16)]:
            lbp = local_binary_pattern(image, n_points, radius, method='uniform')
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
            features.extend(lbp_hist)
    except:
        # 如果skimage不可用，使用简单的纹理特征
        for kernel_size in [3, 5, 7]:
            kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
            filtered = cv2.filter2D(image, -1, kernel)
            features.extend([np.mean(filtered), np.std(filtered)])
    
    # HOG特征 (使用skimage)
    try:
        from skimage.feature import hog
        resized = cv2.resize(image, (64, 64))
        hog_features = hog(resized, orientations=9, pixels_per_cell=(8, 8),
                          cells_per_block=(2, 2), block_norm='L2-Hys')
        features.extend(hog_features[:50])  # 取前50个特征
    except:
        # 如果HOG计算失败，使用梯度统计特征
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        for i in range(5):
            features.extend([np.mean(grad_x), np.std(grad_x), np.mean(grad_y), np.std(grad_y)])
    
    # Gabor滤波器特征
    for theta in [0, 45, 90, 135]:
        for frequency in [0.1, 0.3, 0.5]:
            kernel = cv2.getGaborKernel((21, 21), 5, np.radians(theta), 
                                      2*np.pi*frequency, 0.5, 0, ktype=cv2.CV_32F)
            gabor_response = cv2.filter2D(image, cv2.CV_8UC3, kernel)
            features.extend([np.mean(gabor_response), np.std(gabor_response)])
    
    # GLCM特征 (灰度共生矩阵)
    try:
        from skimage.feature import graycomatrix, graycoprops
        glcm = graycomatrix(image, [1, 2], [0, 45, 90, 135], levels=256, symmetric=True, normed=True)
        for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy']:
            features.extend(graycoprops(glcm, prop).flatten())
    except:
        features.extend([0] * 32)  # 如果GLCM计算失败，填充0
    
    # 边缘特征
    edges = cv2.Canny(image, 50, 150)
    features.extend([np.sum(edges > 0), np.mean(edges), np.std(edges)])
    
    # 轮廓特征
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        features.extend([area, perimeter, area/perimeter if perimeter > 0 else 0])
    else:
        features.extend([0, 0, 0])
    
    # 形状特征
    moments = cv2.moments(image)
    if moments['m00'] != 0:
        cx = moments['m10'] / moments['m00']
        cy = moments['m01'] / moments['m00']
        features.extend([cx, cy, moments['m00'], moments['m10'], moments['m01']])
    else:
        features.extend([0, 0, 0, 0, 0])
    
    # 频域特征
    f_transform = np.fft.fft2(image)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = np.log(np.abs(f_shift) + 1)
    features.extend([np.mean(magnitude_spectrum), np.std(magnitude_spectrum)])
    
    # 梯度特征
    grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    features.extend([np.mean(gradient_magnitude), np.std(gradient_magnitude)])
    
    return np.array(features)

def load_and_preprocess_data(data_dir):
    """加载和预处理数据"""
    X, y = [], []
    
    for label in ['PMCI', 'SMCI']:
        label_dir = os.path.join(data_dir, label)
        if not os.path.exists(label_dir):
            continue
            
        files = [f for f in os.listdir(label_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        print(f"正在处理 {label} 类别，共 {len(files)} 个文件...")
        
        for i, filename in enumerate(files):
            if i % 50 == 0:
                print(f"  已处理 {i}/{len(files)} 个文件")
                
            filepath = os.path.join(label_dir, filename)
            try:
                image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    processed_image = advanced_image_preprocessing(image)
                    features = extract_comprehensive_features(processed_image)
                    X.append(features)
                    y.append(label)
            except Exception as e:
                print(f"处理文件 {filepath} 时出错: {e}")
                continue
        
        print(f"  已完成 {label} 类别处理")
    
    return np.array(X), np.array(y)

def find_optimal_threshold(y_true, y_proba, metric='f1'):
    """寻找最优分类阈值"""
    thresholds = np.arange(0.1, 0.9, 0.01)
    best_threshold = 0.5
    best_score = 0
    
    for threshold in thresholds:
        y_pred = (y_proba[:, 1] >= threshold).astype(int)
        
        if metric == 'f1':
            score = f1_score(y_true, y_pred, average='macro')
        else:
            score = f1_score(y_true, y_pred, average='macro')
            
        if score > best_score:
            best_score = score
            best_threshold = threshold
    
    return best_threshold, best_score

def main():
    print("=" * 80)
    print("阿尔茨海默症轻度认知障碍疾病预测 - 阈值优化流水线")
    print("=" * 80)
    
    # 1. 加载和预处理训练数据
    print("1. 加载和预处理训练数据...")
    train_dir = "train/train"
    X, y = load_and_preprocess_data(train_dir)
    
    print(f"总训练样本数: {len(X)}")
    unique, counts = np.unique(y, return_counts=True)
    for label, count in zip(unique, counts):
        print(f"{label}: {count}")
    if len(X) > 0:
        print(f"特征维度: {X.shape[1]}")
    else:
        print("错误: 没有成功加载任何训练数据")
        return
    
    # 2. 编码标签
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # 3. 计算类别权重
    class_weights = compute_class_weight('balanced', classes=np.unique(y_encoded), y=y_encoded)
    class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
    print(f"类别权重: {class_weight_dict}")
    
    # 4. 分割数据
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}")
    
    # 5. 特征选择和标准化
    print("进行特征选择...")
    selector = SelectKBest(score_func=f_classif, k=min(200, X.shape[1]))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_val_selected = selector.transform(X_val)
    print(f"选择的特征数: {X_train_selected.shape[1]}")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_val_scaled = scaler.transform(X_val_selected)
    
    # 6. 训练带类别权重的模型
    print("\n训练带类别权重的模型...")
    
    models = {
        'RandomForest': RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_split=5,
            class_weight='balanced', random_state=42, n_jobs=-1
        ),
        'SVM': SVC(
            C=10, gamma='scale', kernel='rbf', probability=True,
            class_weight='balanced', random_state=42
        ),
        'LogisticRegression': LogisticRegression(
            C=1.0, class_weight='balanced', random_state=42, max_iter=1000
        ),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=8,
            random_state=42
        )
    }
    
    best_model = None
    best_score = 0
    best_threshold = 0.5
    model_results = {}
    
    for name, model in models.items():
        print(f"\n训练 {name}...")
        
        # 训练模型
        model.fit(X_train_scaled, y_train)
        
        # 获取概率预测
        y_proba = model.predict_proba(X_val_scaled)
        
        # 寻找最优阈值
        threshold, score = find_optimal_threshold(y_val, y_proba)
        
        # 使用最优阈值进行预测
        y_pred_optimal = (y_proba[:, 1] >= threshold).astype(int)
        
        # 计算性能指标
        f1_macro = f1_score(y_val, y_pred_optimal, average='macro')
        
        model_results[name] = {
            'model': model,
            'threshold': threshold,
            'f1_score': f1_macro,
            'y_proba': y_proba
        }
        
        print(f"{name} - 最优阈值: {threshold:.3f}, Macro F1: {f1_macro:.4f}")
        
        if f1_macro > best_score:
            best_score = f1_macro
            best_model = model
            best_threshold = threshold
    
    print(f"\n最佳模型性能: Macro F1 = {best_score:.4f}, 最优阈值 = {best_threshold:.3f}")
    
    # 7. 概率校准
    print("\n进行概率校准...")
    calibrated_model = CalibratedClassifierCV(best_model, method='isotonic', cv=3)
    calibrated_model.fit(X_train_scaled, y_train)
    
    # 校准后的预测
    y_proba_cal = calibrated_model.predict_proba(X_val_scaled)
    threshold_cal, score_cal = find_optimal_threshold(y_val, y_proba_cal)
    y_pred_cal = (y_proba_cal[:, 1] >= threshold_cal).astype(int)
    f1_cal = f1_score(y_val, y_pred_cal, average='macro')
    
    print(f"校准后模型 - 最优阈值: {threshold_cal:.3f}, Macro F1: {f1_cal:.4f}")
    
    # 选择最佳模型
    if f1_cal > best_score:
        final_model = calibrated_model
        final_threshold = threshold_cal
        final_score = f1_cal
        print("使用校准后的模型")
    else:
        final_model = best_model
        final_threshold = best_threshold
        final_score = best_score
        print("使用原始模型")
    
    # 8. 预测测试集
    print("\n3. 预测测试集...")
    test_dir = "test/test"
    test_files = [f for f in os.listdir(test_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    test_files.sort()
    
    print(f"测试集文件数量: {len(test_files)}")
    
    X_test = []
    test_filenames = []
    
    for i, filename in enumerate(test_files):
        if i % 50 == 0:
            print(f"  已处理 {i}/{len(test_files)} 个测试文件")
            
        filepath = os.path.join(test_dir, filename)
        try:
            image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if image is not None:
                processed_image = advanced_image_preprocessing(image)
                features = extract_comprehensive_features(processed_image)
                X_test.append(features)
                test_filenames.append(filename)
        except Exception as e:
            print(f"处理测试文件 {filepath} 时出错: {e}")
            continue
    
    X_test = np.array(X_test)
    X_test_selected = selector.transform(X_test)
    X_test_scaled = scaler.transform(X_test_selected)
    
    # 使用最优阈值进行预测
    y_test_proba = final_model.predict_proba(X_test_scaled)
    y_test_pred = (y_test_proba[:, 1] >= final_threshold).astype(int)
    y_test_labels = le.inverse_transform(y_test_pred)
    
    # 保存结果
    submission = pd.DataFrame({
        'uuid': [f.split('.')[0] for f in test_filenames],
        'label': y_test_labels
    })
    
    submission.to_csv('submission.csv', index=False)
    print("\n预测结果已保存到 submission.csv")
    print(f"预测样本数: {len(submission)}")
    print("预测标签分布:")
    print(submission['label'].value_counts())
    
    print("\n=" * 80)
    print("阈值优化流水线完成!")
    print(f"最佳Macro F1 Score: {final_score:.4f}")
    print(f"最优分类阈值: {final_threshold:.3f}")
    print("=" * 80)

if __name__ == "__main__":
    main()