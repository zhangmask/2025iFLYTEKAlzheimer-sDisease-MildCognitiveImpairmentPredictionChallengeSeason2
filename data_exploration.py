import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import seaborn as sns
from PIL import Image

def explore_dataset():
    """
    探索数据集的基本信息
    """
    print("=" * 50)
    print("阿尔茨海默症轻度认知障碍疾病预测 - 数据探索分析")
    print("=" * 50)
    
    # 数据路径
    train_pmci_path = "train/train/PMCI"
    train_smci_path = "train/train/SMCI"
    test_path = "test/test"
    
    # 1. 统计训练数据数量
    pmci_files = [f for f in os.listdir(train_pmci_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
    smci_files = [f for f in os.listdir(train_smci_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
    test_files = [f for f in os.listdir(test_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"\n📊 数据集统计:")
    print(f"PMCI (进展型轻度认知障碍) 样本数: {len(pmci_files)}")
    print(f"SMCI (稳定型轻度认知障碍) 样本数: {len(smci_files)}")
    print(f"测试集样本数: {len(test_files)}")
    print(f"总训练样本数: {len(pmci_files) + len(smci_files)}")
    
    # 2. 分析文件格式分布
    def get_file_extensions(files):
        extensions = [os.path.splitext(f)[1].lower() for f in files]
        return Counter(extensions)
    
    pmci_ext = get_file_extensions(pmci_files)
    smci_ext = get_file_extensions(smci_files)
    test_ext = get_file_extensions(test_files)
    
    print(f"\n📁 文件格式分布:")
    print(f"PMCI: {dict(pmci_ext)}")
    print(f"SMCI: {dict(smci_ext)}")
    print(f"测试集: {dict(test_ext)}")
    
    # 3. 分析图像尺寸分布
    def analyze_image_sizes(folder_path, files, label, sample_size=50):
        """
        分析图像尺寸分布
        """
        sizes = []
        channels = []
        file_sizes = []
        
        # 随机采样以提高效率
        sample_files = np.random.choice(files, min(sample_size, len(files)), replace=False)
        
        for file in sample_files:
            try:
                file_path = os.path.join(folder_path, file)
                
                # 使用PIL读取图像信息
                with Image.open(file_path) as img:
                    width, height = img.size
                    mode = img.mode
                    sizes.append((width, height))
                    
                    # 判断通道数
                    if mode == 'RGB':
                        channels.append(3)
                    elif mode == 'RGBA':
                        channels.append(4)
                    elif mode == 'L':
                        channels.append(1)
                    else:
                        channels.append(len(mode))
                
                # 文件大小
                file_size = os.path.getsize(file_path) / 1024  # KB
                file_sizes.append(file_size)
                
            except Exception as e:
                print(f"读取文件 {file} 时出错: {e}")
                continue
        
        if sizes:
            sizes_array = np.array(sizes)
            print(f"\n🖼️  {label} 图像分析 (样本数: {len(sizes)}):")
            print(f"   尺寸范围: 宽度 {sizes_array[:, 0].min()}-{sizes_array[:, 0].max()}, 高度 {sizes_array[:, 1].min()}-{sizes_array[:, 1].max()}")
            print(f"   平均尺寸: {sizes_array[:, 0].mean():.1f} x {sizes_array[:, 1].mean():.1f}")
            print(f"   通道数分布: {dict(Counter(channels))}")
            print(f"   文件大小: {np.mean(file_sizes):.1f} ± {np.std(file_sizes):.1f} KB")
            
            return sizes, channels, file_sizes
        return [], [], []
    
    # 分析各类别图像
    pmci_sizes, pmci_channels, pmci_file_sizes = analyze_image_sizes(train_pmci_path, pmci_files, "PMCI")
    smci_sizes, smci_channels, smci_file_sizes = analyze_image_sizes(train_smci_path, smci_files, "SMCI")
    test_sizes, test_channels, test_file_sizes = analyze_image_sizes(test_path, test_files, "测试集")
    
    # 4. 数据平衡性分析
    print(f"\n⚖️  数据平衡性分析:")
    total_train = len(pmci_files) + len(smci_files)
    pmci_ratio = len(pmci_files) / total_train * 100
    smci_ratio = len(smci_files) / total_train * 100
    print(f"PMCI 占比: {pmci_ratio:.1f}%")
    print(f"SMCI 占比: {smci_ratio:.1f}%")
    
    if abs(pmci_ratio - 50) > 10:
        print("⚠️  数据不平衡，建议在训练时使用类别权重或数据增强")
    else:
        print("✅ 数据相对平衡")
    
    # 5. 样本图像预览
    def preview_samples(folder_path, files, label, num_samples=3):
        """
        预览样本图像
        """
        print(f"\n🔍 {label} 样本预览:")
        sample_files = np.random.choice(files, min(num_samples, len(files)), replace=False)
        
        for i, file in enumerate(sample_files):
            try:
                file_path = os.path.join(folder_path, file)
                img = cv2.imread(file_path)
                if img is not None:
                    print(f"   样本 {i+1}: {file} - 尺寸: {img.shape}")
                else:
                    print(f"   样本 {i+1}: {file} - 无法读取")
            except Exception as e:
                print(f"   样本 {i+1}: {file} - 读取错误: {e}")
    
    preview_samples(train_pmci_path, pmci_files, "PMCI")
    preview_samples(train_smci_path, smci_files, "SMCI")
    
    # 6. 生成数据探索报告
    report = {
        'dataset_summary': {
            'pmci_count': len(pmci_files),
            'smci_count': len(smci_files),
            'test_count': len(test_files),
            'total_train': len(pmci_files) + len(smci_files)
        },
        'file_formats': {
            'pmci': dict(pmci_ext),
            'smci': dict(smci_ext),
            'test': dict(test_ext)
        },
        'balance_analysis': {
            'pmci_ratio': pmci_ratio,
            'smci_ratio': smci_ratio,
            'is_balanced': abs(pmci_ratio - 50) <= 10
        }
    }
    
    print(f"\n📋 数据探索完成!")
    print(f"\n💡 关键发现:")
    print(f"   1. 数据集包含 {len(pmci_files)} 个PMCI样本和 {len(smci_files)} 个SMCI样本")
    print(f"   2. 数据{'平衡' if report['balance_analysis']['is_balanced'] else '不平衡'}")
    print(f"   3. 图像格式混合，需要统一预处理")
    print(f"   4. 测试集包含 {len(test_files)} 个样本")
    
    return report

if __name__ == "__main__":
    # 设置随机种子
    np.random.seed(42)
    
    # 执行数据探索
    report = explore_dataset()
    
    print("\n" + "="*50)
    print("数据探索分析完成！")
    print("="*50)