import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
import random

class DermoscopyCaptionDataset(Dataset):
    def __init__(self, image_dir, mask_dir, feature_dir, image_size=256, is_train=True):
        """
        :param image_dir: 存放图像的目录
        :param mask_dir: 存放掩码的目录
        :param feature_dir: 刚才提取的 .pt 特征存放目录 (例如 '/hd4t/zjq/projects/data/ISIC/val/features')
        :param image_size: 缩放的统一尺寸（默认256）
        :param is_train: 是否为训练集（控制是否做数据增强）
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.feature_dir = feature_dir
        self.image_size = image_size
        self.is_train = is_train
        
        # 获取所有图像文件名
        self.image_filenames = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

    def __len__(self):
        return len(self.image_filenames)

    def transform(self, image, mask):
        # 1. 调整大小 Resize
        image = TF.resize(image, [self.image_size, self.image_size], interpolation=Image.BILINEAR)
        mask = TF.resize(mask, [self.image_size, self.image_size], interpolation=Image.NEAREST)

        # 2. 随机水平翻转
        if self.is_train and random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        # 3. 随机垂直翻转
        if self.is_train and random.random() > 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        # 4. 转换为 Tensor
        image = TF.to_tensor(image)  # 值域 [0, 1]
        mask = TF.to_tensor(mask)    # 值域 [0, 1]
        
        # 5. DDPM 图像归一化至 [-1, 1] 区间
        image = TF.normalize(image, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        
        return image, mask

    def __getitem__(self, idx):
        img_name = self.image_filenames[idx]
        # 去除后缀获取 image_id (例如 "17_ISIC_0009945.jpg" -> "17_ISIC_0009945")
        image_id = os.path.splitext(img_name)[0]
        
        # ==========================================
        # 1. 加载图像和掩码
        # ==========================================
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        # 掩码的文件名规则为 xxxxx_segmentation.png
        mask_path = os.path.join(self.mask_dir, f"{image_id}_segmentation.png")
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
        else:
            # 如果部分图像没有掩码，默认返回全黑(0)的掩码
            mask = Image.new('L', image.size, 0)
            
        # 图像和掩码应用相同的空间变换（Resize、Flip）
        image_tensor, mask_tensor = self.transform(image, mask)
        
        # ==========================================
        # 2. 加载预提取的 8 维度 BioMedCLIP 特征
        # ==========================================
        feature_path = os.path.join(self.feature_dir, f"{image_id}.pt")
        if os.path.exists(feature_path):
            # 加载特征，添加 map_location='cpu' 避免显存泄漏
            context_features = torch.load(feature_path, map_location='cpu')
            
            # 如果你之前保存时带了 batch 维度 [1, 8, d_model]，这里需要去掉变成 [8, d_model]
            if context_features.dim() == 3 and context_features.size(0) == 1:
                context_features = context_features.squeeze(0)
            
            context_features = context_features.float()
        else:
            # 如果某个图像没有对应的特征（兜底防报错）
            print(f"Warning: Feature not found for {image_id}, using zero padding.")
            context_features = torch.zeros((8, 512), dtype=torch.float32)

        return {
            'data': image_tensor,       # [3, H, W], 范围 [-1, 1]
            'label': mask_tensor,       # [1, H, W], 范围 [0, 1]
            'cond': context_features,   # [8, d_model]
            'image_id': image_id        # 方便推理时指定图片
        }
