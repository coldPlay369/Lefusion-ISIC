import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel

class MedicalConditionUNet(nn.Module):
    def __init__(
        self,
        sample_size=256,
        in_channels=3,
        out_channels=3,
        cross_attention_dim=512, # 对应你 BioMedCLIP 特征的维度 d_model
    ):
        super().__init__()
        
        # 初始化 Diffusers 的 2D 条件 UNet
        self.unet = UNet2DConditionModel(
            sample_size=sample_size,
            in_channels=in_channels,
            out_channels=out_channels,
            layers_per_block=2,
            block_out_channels=(128, 256, 256, 512),
            down_block_types=(
                "DownBlock2D",
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
            ),
            up_block_types=(
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
                "UpBlock2D",
            ),
            cross_attention_dim=cross_attention_dim,
            addition_embed_type=None,
            # 关键修复：禁用默认的 encoder_hid_proj
            encoder_hid_dim=None,
        )

    def forward(self, x, time=None, cond=None, **kwargs):
        """
        :param x: 加噪后的图像特征，形状 [B, 3, 256, 256]
        :param time: 扩散模型的时间步，形状 [B]
        :param cond: 你的 8 个 BioMedCLIP 条件特征，形状 [B, 8, 512]
        """
        # DataParallel 极其容易把 kwargs 里的参数弄丢，所以我们要显式地从 kwargs 里捞出来
        if cond is None and 'cond' in kwargs:
            cond = kwargs['cond']
            
        # 如果依然是 None（比如无条件生成阶段），我们要提供一个默认的占位符张量，
        # 而不能直接传 None 给 UNet2DConditionModel，否则它会触发错误的 Self-Attention 退化。
        if cond is None:
            batch_size = x.shape[0]
            # 制造一个全 0 的序列，形状为 [B, 8, 512]
            cond = torch.zeros((batch_size, 8, self.unet.config.cross_attention_dim), device=x.device, dtype=x.dtype)
        else:
            cond = cond.to(dtype=x.dtype)

        # Diffusers UNet 返回的是一个 UNet2DConditionOutput 对象，提取其中的 .sample
        return self.unet(
            sample=x, 
            timestep=time, 
            encoder_hidden_states=cond
        ).sample

    def forward_with_cond_scale(self, x, time, cond=None, cond_scale=1.0, **kwargs):
        # 兼容推理时的 CFG (Classifier-Free Guidance) 调用
        return self.forward(x, time=time, cond=cond, **kwargs)
