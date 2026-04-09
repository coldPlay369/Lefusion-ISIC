from torch.utils.data import DataLoader
import os
from dataset import LIDCDataset, LIDCInDataset
from dataset import EMIDECDataset, EMIDECInDataset
from dataset.dermoscopy_dataset import DermoscopyCaptionDataset


def get_inference_dataloader(dataset_root_dir, test_txt_dir,batch_size=1, drop_last=False, data_type=''):
    if data_type == 'lidc':
        train_dataset = LIDCInDataset(root_dir=dataset_root_dir, test_txt_dir=test_txt_dir)
        loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=drop_last
        )
    elif data_type == 'emidec':
        train_dataset = EMIDECInDataset(root_dir=dataset_root_dir)
        loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=drop_last
        )
    elif data_type == 'isic':
        train_dataset = DermoscopyCaptionDataset(
            image_dir=os.path.join(dataset_root_dir, "image"),
            mask_dir=os.path.join(dataset_root_dir, "mask"),
            feature_dir=os.path.join(dataset_root_dir, "features"),
            image_size=256,
            is_train=False
        )
        loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=False, num_workers=2, drop_last=drop_last
        )
    return loader

def get_train_dataset(cfg):
    if cfg.dataset.data_type == 'lidc':
        train_dataset = LIDCDataset(root_dir=cfg.dataset.root_dir, test_txt_dir=cfg.dataset.test_txt_dir)
        sampler = None
    elif cfg.dataset.data_type == 'emidec':
        train_dataset = EMIDECDataset(root_dir=cfg.dataset.root_dir)
        sampler = None
    elif cfg.dataset.data_type == 'isic':
        # 从配置中读取 isic 数据集的各个路径
        base_dir = cfg.dataset.root_dir
        train_dataset = DermoscopyCaptionDataset(
            image_dir=os.path.join(base_dir, "image"),
            mask_dir=os.path.join(base_dir, "mask"),
            feature_dir=os.path.join(base_dir, "features"),
            image_size=cfg.model.diffusion_img_size, # 从模型配置里读取分辨率
            is_train=True
        )
        sampler = None
    else:
        raise ValueError(f"Unknown data_type: {cfg.dataset.data_type}")
    return train_dataset, sampler


