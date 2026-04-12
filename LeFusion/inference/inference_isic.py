import os
import sys
import torch
import torch.nn.functional as F
import hydra
from omegaconf import DictConfig
from tqdm import tqdm
from PIL import Image
import torchvision.transforms.functional as TF

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, parent_dir)

from ddpm.unet_diffusers import MedicalConditionUNet
from ddpm.diffusion import GaussianDiffusion_Nolatent
from get_dataset.get_dataset import get_inference_dataloader

def load_target_condition(feature_dir, target_id):
    """
    Load a target condition (e.g., healthy features) from a specific .pt file.
    """
    feature_path = os.path.join(feature_dir, f"{target_id}.pt")
    if os.path.exists(feature_path):
        context_features = torch.load(feature_path, map_location='cpu')
        if context_features.dim() == 3 and context_features.size(0) == 1:
            context_features = context_features.squeeze(0)
        return context_features.float().unsqueeze(0) # [1, 8, 512]
    else:
        print(f"Warning: Target condition {target_id} not found. Using zero padding.")
        return torch.zeros((1, 8, 512), dtype=torch.float32)

@hydra.main(config_path='../train/config', config_name='base_cfg', version_base=None)
def main(cfg: DictConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Initialize the UNet for ISIC (MedicalConditionUNet)
    model = MedicalConditionUNet(
        sample_size=cfg.model.diffusion_img_size,
        in_channels=cfg.model.diffusion_num_channels,
        out_channels=cfg.model.diffusion_num_channels,
        cross_attention_dim=cfg.model.cond_dim,
    )
    
    # In training, model was wrapped with DataParallel. 
    # We should handle state_dict keys properly.
    model = torch.nn.DataParallel(model)

    # 2. Initialize the Diffusion process
    diffusion = GaussianDiffusion_Nolatent(
        model,
        image_size=cfg.model.diffusion_img_size,
        num_frames=cfg.model.diffusion_depth_size,
        channels=cfg.model.diffusion_num_channels,
        timesteps=cfg.model.timesteps,
        loss_type=cfg.model.loss_type,
        device=device,
        data_type='isic'
    ).to(device)

    # 3. Load trained weights
    model_path = cfg.model.get('load_milestone', None)
    if model_path and os.path.exists(model_path):
        print(f"Loading weights from {model_path}")
        data = torch.load(model_path, map_location=device)
        # Handle dict format from Trainer
        if 'model' in data:
            diffusion.load_state_dict(data['model'])
        else:
            diffusion.load_state_dict(data)
    else:
        print("Warning: No valid model path provided in cfg.model.load_milestone. Using random weights!")

    diffusion.eval()

    # 4. Prepare Dataloader
    dataset_root = cfg.dataset.root_dir
    # Assuming test/val set for inference
    inference_dir = dataset_root.replace('train', 'val') if 'train' in dataset_root else dataset_root
    
    # ---------------------------------------------------------
    # 修改：支持指定单张图片进行推理
    # ---------------------------------------------------------
    # 您可以在配置文件中或者在这里直接硬编码您想要推理的图片名字（不带后缀，例如 "17_ISIC_0009945"）
    # 假设图片在 /hd4t/zjq/projects/data/ISIC/val/image 下
    target_image_id = getattr(cfg.model, 'target_image_id', None) # 优先从配置读取
    # 如果想直接在代码里改，可以取消注释下面这行并填入图片ID
    target_image_id = "17_ISIC_0001769" 
    
    if target_image_id is not None:
        print(f"Targeting single image: {target_image_id}")
        
    dl = get_inference_dataloader(
        dataset_root_dir=inference_dir,
        test_txt_dir='',
        batch_size=1, # Process one by one for counterfactual
        drop_last=False,
        data_type='isic'
    )
    
    output_dir = os.path.join(cfg.model.results_folder, 'counterfactual_results')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Starting counterfactual inference... Results will be saved to {output_dir}")

    for idx, batch in enumerate(tqdm(dl, desc="Inference")):
        current_image_id = batch.get('image_id', [None])[0]
        
        # ---------------------------------------------------------
        # 修改：如果指定了单张图片，且当前图片不匹配，则跳过
        # ---------------------------------------------------------
        if target_image_id is not None and current_image_id != target_image_id:
            continue
            
        print(f"\nProcessing image: {current_image_id}")
        
        original_img = batch['data'].to(device) # [1, 3, 256, 256], range [-1, 1]
        mask = batch['label'].to(device) # [1, 1, 256, 256]
        original_cond = batch['cond'].to(device) # [1, 8, 512]
        
        # User requested to use the original condition directly without modification
        # target_cond = original_cond
        
        # ---------------------------------------------------------
        # 修改：读取新的反事实特征
        # ---------------------------------------------------------
        target_feature_dir = "/hd4t/zjq/projects/data/ISIC/val/counterfact_features"
        # 假设新特征的文件名也是基于 current_image_id 命名的（例如 "17_ISIC_0009945.pt"）
        target_cond = load_target_condition(target_feature_dir, current_image_id).to(device)
        
        # Unconditional context for CFG
        uncond = torch.zeros_like(original_cond).to(device)

        # --- Counterfactual Generation Process (DDIM Exact Inversion) ---
        
        # 1. Forward Inversion: x0 -> xT
        num_ddim_steps = 50
        # 必须设为 0，让模型从纯噪声重新生成病灶区域
        skip_steps = 15 
        
        # 【重要修复】：正向反演时，通常不使用 CFG（即 cfg_scale=1.0）
        # 否则会将图像特征推向极端分布，导致反向生成时失去控制
        xT, zs, xts = diffusion.ddim_forward_process(
            x0=original_img,
            cond=original_cond,
            uncond=uncond,
            cfg_scale=1.0,  # 修复：设为 1.0
            num_steps=num_ddim_steps,
            mask=mask, # 恢复为使用原始掩码
            skip_steps=skip_steps
        )
        
        # 2. Reverse Generation with Mask Injection: xT -> x0'
        # 此时使用目标条件 target_cond 和较大的 cfg_scale 来强烈引导生成
        counterfactual_img = diffusion.ddim_reverse_process(
            xT=xT,
            mask=mask, # 恢复为使用原始掩码
            xts=xts,
            target_cond=target_cond,
            uncond=uncond,
            cfg_scale=10.0, # 反向生成时使用强引导（10.0~15.0）
            num_steps=num_ddim_steps,
            skip_steps=skip_steps
        )
        
        # Enforce exact background preservation (prevents any floating point or mask boundary artifacts)
        counterfactual_img = mask * counterfactual_img + (1 - mask) * original_img
        
        # --- Save Results ---
        # Convert [-1, 1] back to [0, 1]
        orig_img_save = (original_img[0].cpu() + 1) * 0.5
        cf_img_save = (counterfactual_img[0].cpu() + 1) * 0.5
        
        # Clamp to [0, 1]
        orig_img_save = orig_img_save.clamp(0, 1)
        cf_img_save = cf_img_save.clamp(0, 1)
        
        orig_pil = TF.to_pil_image(orig_img_save)
        cf_pil = TF.to_pil_image(cf_img_save)
        
        # Save side by side
        w, h = orig_pil.size
        combined = Image.new('RGB', (w * 2, h))
        combined.paste(orig_pil, (0, 0))
        combined.paste(cf_pil, (w, 0))
        
        combined.save(os.path.join(output_dir, f"sample_{current_image_id}_counterfactual.png"))
        
        # 如果指定了单张图片，处理完这一张后即可直接退出
        if target_image_id is not None:
            break
            
        if idx >= 8: # 先生成3张图片(idx: 0, 1, 2)进行快速测试
            break

    print("Inference completed.")

if __name__ == "__main__":
    main()
