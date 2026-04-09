import os
import sys
import torch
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

    # RePaint configuration
    class Conf:
        def get(self, key, default_val=None):
            return getattr(self, key, default_val)
            
        def get_inpa_mask(self, x):
            return torch.zeros_like(x) # Fallback mask method
            
    conf = Conf()
    conf.inpa_inj_sched_prev_cumnoise = False
    conf.schedule_jump_params = {
        't_T': cfg.model.timesteps,
        'n_sample': 1,
        'jump_length': 5,
        'jump_n_sample': 5
    }

    for idx, batch in enumerate(tqdm(dl, desc="Inference")):
        original_img = batch['data'].to(device) # [1, 3, 256, 256], range [-1, 1]
        mask = batch['label'].to(device) # [1, 1, 256, 256]
        original_cond = batch['cond'].to(device) # [1, 8, 512]
        
        # User requested to use the original condition directly without modification
        target_cond = original_cond

        # --- Counterfactual Generation Process (RePaint) ---
        
        model_kwargs = {
            'gt': original_img,
            'gt_keep_mask': mask  # 1 for lesion, 0 for background
        }
        
        # We start from pure noise for the whole image. The RePaint logic inside diffusion.py 
        # will automatically enforce the background to be original_img (plus appropriate noise at each timestep).
        b, c, h, w = original_img.shape
        shape = (b, c, h, w)
        
        counterfactual_img = diffusion.p_sample_loop_repaint(
            shape=shape,
            model_kwargs=model_kwargs,
            device=device,
            progress=True, # 开启内部进度条，方便查看生成过程
            conf=conf,
            cond=target_cond,
            cond_scale=5.0 
        )
        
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
        
        combined.save(os.path.join(output_dir, f"sample_{idx}_counterfactual.png"))
        
        if idx >= 2: # 先生成3张图片(idx: 0, 1, 2)进行快速测试
            break

    print("Inference completed.")

if __name__ == "__main__":
    main()
