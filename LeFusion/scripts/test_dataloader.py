import os
import sys
import torch
from torch.utils.data import DataLoader

# 将项目根目录加入 sys.path，以便能够正确导入 dataset 模块
# 将 /hd4t/zjq/projects/LeFusion/LeFusion 加入路径，使得 'dataset' 成为顶级模块
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from dataset.dermoscopy_dataset import DermoscopyCaptionDataset

def test_dataloader():
    print("=== 开始测试 DermoscopyCaptionDataset 数据加载器 ===")
    
    # 假设你的数据路径格式如下，如果不一致请根据实际情况修改
    # 用户之前提供的特征路径: /hd4t/zjq/projects/data/ISIC/train/features
    base_data_dir = "/hd4t/zjq/projects/data/ISIC/train"
    image_dir = os.path.join(base_data_dir, "image")     # 替换为你的真实图片路径
    mask_dir = os.path.join(base_data_dir, "mask")       # 替换为你的真实掩码路径
    feature_dir = os.path.join(base_data_dir, "features") # 你刚才提到的特征路径

    print(f"使用的 Image 路径: {image_dir}")
    print(f"使用的 Mask 路径: {mask_dir}")
    print(f"使用的 Feature 路径: {feature_dir}")

    # 简单检查路径是否存在，但即使不存在也允许继续往下执行打印报错
    if not os.path.exists(image_dir):
        print(f"\n[警告] 图像目录 {image_dir} 不存在！请修改本脚本里的路径配置。")
        return
    if not os.path.exists(feature_dir):
        print(f"\n[警告] 特征目录 {feature_dir} 不存在！请修改本脚本里的路径配置。")
        return

    # 初始化 Dataset
    try:
        dataset = DermoscopyCaptionDataset(
            image_dir=image_dir,
            mask_dir=mask_dir,
            feature_dir=feature_dir,
            image_size=256,
            is_train=True
        )
        print(f"\n成功初始化 Dataset，数据集大小: {len(dataset)}")
    except Exception as e:
        print(f"\n[错误] Dataset 初始化失败: {e}")
        return

    if len(dataset) == 0:
        print("\n[警告] 数据集为空，请检查目录下是否有对应的图像文件。")
        return

    # 包装进 DataLoader
    batch_size = 4
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    # 获取一个 Batch 并打印信息
    print("\n--- 获取一个 Batch 并验证维度 ---")
    for i, batch in enumerate(dataloader):
        images = batch['data']
        labels = batch['label']
        conds = batch['cond']

        print(f"【图片信息 data】")
        print(f" -> 形状: {images.shape} (期望值: [{batch_size}, 3, 256, 256])")
        print(f" -> 数据类型: {images.dtype}")
        print(f" -> 值域范围: [{images.min().item():.4f}, {images.max().item():.4f}] (期望值: [-1.0, 1.0])")
        
        print(f"\n【掩码信息 label】")
        print(f" -> 形状: {labels.shape} (期望值: [{batch_size}, 1, 256, 256])")
        print(f" -> 数据类型: {labels.dtype}")
        print(f" -> 值域范围: [{labels.min().item():.4f}, {labels.max().item():.4f}] (期望值: [0.0, 1.0])")

        print(f"\n【条件信息 cond】")
        print(f" -> 形状: {conds.shape} (期望值: [{batch_size}, 8, 512] 假设 d_model=512)")
        print(f" -> 数据类型: {conds.dtype}")
        
        break # 验证一个 batch 即可
        
    print("\n=== 测试完成 ===")

if __name__ == "__main__":
    test_dataloader()
