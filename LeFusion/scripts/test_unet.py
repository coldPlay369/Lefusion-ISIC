import torch
import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ddpm.unet_diffusers import MedicalConditionUNet

def test_unet_forward():
    print("=== 测试 MedicalConditionUNet (Diffusers) ===")
    # 假设我们有一个 batch=4，图片大小 256x256，通道为3
    batch_size = 4
    x = torch.randn(batch_size, 3, 256, 256)
    
    # 随机生成时间步
    time = torch.randint(0, 1000, (batch_size,))
    
    # 生成 8 个条件的 BioMedCLIP 向量，维度假设为 512
    cond = torch.randn(batch_size, 8, 512)

    # 实例化我们的网络
    model = MedicalConditionUNet(
        sample_size=256,
        in_channels=3,
        out_channels=3,
        cross_attention_dim=512
    )

    print(f"输入 x 形状: {x.shape}")
    print(f"输入 time 形状: {time.shape}")
    print(f"输入 cond 形状: {cond.shape}")

    # 测试前向传播
    try:
        out = model(x=x, time=time, cond=cond)
        print(f"\n前向传播成功！输出形状: {out.shape} (期望值: [4, 3, 256, 256])")
        
        # 测试 CFG 调用方法
        out_cfg = model.forward_with_cond_scale(x=x, time=time, cond=cond, cond_scale=2.0)
        print(f"CFG 兼容方法测试成功！输出形状: {out_cfg.shape}")
        
    except Exception as e:
        print(f"\n[错误] 前向传播失败: {e}")

if __name__ == "__main__":
    test_unet_forward()
