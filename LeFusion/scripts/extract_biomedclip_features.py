import json
import os
import torch
import open_clip  # 确保你安装了 open_clip_torch
from tqdm import tqdm
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Extract BioMedCLIP features for 8-item captions.")
    parser.add_argument('--caption_file', type=str, default='/hd4t/zjq/projects/data/ISIC/val/val_caption.json', help='Path to the caption JSON file')
    parser.add_argument('--output_dir', type=str, default='/hd4t/zjq/projects/data/ISIC/val/features', help='Directory to save the .pt feature files')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. 路径配置
    caption_file = args.caption_file
    output_dir = args.output_dir # 保存 .pt 的文件夹
    
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 2. 加载 BioMedCLIP
    print("Loading BioMedCLIP model...")
    # 请根据你实际使用的模型权重路径进行修改
    model_name = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    model, _, _ = open_clip.create_model_and_transforms(model_name)
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device)
    model.eval()

    # 3. 读取 caption.json
    with open(caption_file, 'r') as f:
        captions_data = json.load(f)

    print(f"Start extracting features for {len(captions_data)} images...")
    
    # 4. 遍历并提取
    with torch.no_grad():
        for item in tqdm(captions_data):
            image_id = item['image_id']
            caption_list = item['caption']  # 这是一个包含 8 句话的 list
            
            assert len(caption_list) == 8, f"Image {image_id} does not have exactly 8 captions."

            # 将 8 句话 tokenize
            text_tokens = tokenizer(caption_list).to(device)
            
            # 提取特征
            text_features = model.encode_text(text_tokens)  # 形状应该是 [8, d_model] (如 [8, 512])
            
            # (可选) 你可以在这里对特征做 L2 归一化，这对 Cross-Attention 通常有帮助
            # text_features = torch.nn.functional.normalize(text_features, dim=-1)
            
            # 移回 CPU 并保存为 .pt 文件
            text_features = text_features.cpu()
            save_path = os.path.join(output_dir, f"{image_id}.pt")
            torch.save(text_features, save_path)

    print("All features extracted and saved successfully!")

if __name__ == '__main__':
    main()