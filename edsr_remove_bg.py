"""EDSR AI超分辨率 + 去背景（通用版）"""
import cv2
import torch
import torch.nn as nn
import numpy as np
import sys
import os

# EDSR模型定义
class MeanShift(nn.Conv2d):
    def __init__(self, rgb_mean=(0.4488, 0.4371, 0.4040), sign=-1):
        super().__init__(3, 3, 1)
        std = torch.Tensor([1.0, 1.0, 1.0])
        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)
        self.bias.data = sign * torch.Tensor(rgb_mean) / std
        for p in self.parameters():
            p.requires_grad = False

class ResBlock(nn.Module):
    def __init__(self, n_feats=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
        )
    def forward(self, x):
        return x + self.body(x)

class EDSROfficial(nn.Module):
    def __init__(self, n_resblocks=16, n_feats=64, scale=4):
        super().__init__()
        self.sub_mean = MeanShift(sign=-1)
        self.add_mean = MeanShift(sign=1)
        self.head = nn.Sequential(nn.Conv2d(3, n_feats, 3, padding=1))
        body = [ResBlock(n_feats) for _ in range(n_resblocks)]
        body.append(nn.Conv2d(n_feats, n_feats, 3, padding=1))
        self.body = nn.Sequential(*body)
        self.tail = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(n_feats, n_feats*4, 3, padding=1),
                nn.PixelShuffle(2),
                nn.Conv2d(n_feats, n_feats*4, 3, padding=1),
                nn.PixelShuffle(2),
            ),
            nn.Conv2d(n_feats, 3, 3, padding=1),
        )
    def forward(self, x):
        x = self.sub_mean(x)
        h = self.head(x)
        h = h + self.body(h)
        h = self.tail(h)
        return self.add_mean(h)

def process_with_edsr(input_path, output_path):
    """使用EDSR AI超分辨率 + 去背景"""

    print("="*60)
    print("EDSR AI超分辨率 + 去背景")
    print("="*60)

    # 读取图片
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"错误: 无法读取 {input_path}")
        return False

    # 处理Alpha通道
    has_alpha = False
    alpha_original = None
    if len(img.shape) == 3 and img.shape[2] == 4:
        has_alpha = True
        alpha_original = img[:, :, 3]
        # 将透明部分填充为白色
        a = img[:,:,3:4].astype(np.float32)/255.0
        img_rgb = (img[:,:,:3].astype(np.float32)*a + 255*(1-a)).astype(np.uint8)
    else:
        img_rgb = img[:, :, :3]

    h, w = img_rgb.shape[:2]
    print(f"\n原始尺寸: {w} x {h}")

    # 加载EDSR模型
    base_path = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_path, "models", "edsr_baseline_x4-6b446fab.pt")
    if not os.path.exists(model_path):
        print(f"错误: 找不到EDSR模型 {model_path}")
        print("请将 edsr_baseline_x4-6b446fab.pt 放到 models/ 目录下")
        return False

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    model = EDSROfficial(16, 64, 4).to(device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print("✓ EDSR模型加载成功")

    # AI超分辨率处理
    print("\n正在进行AI超分辨率处理（4倍）...")
    with torch.no_grad():
        img_tensor = torch.from_numpy(img_rgb[:,:,::-1].copy()).permute(2,0,1).unsqueeze(0).float().to(device)
        sr_tensor = model(img_tensor).clamp(0, 255)
        sr_img = sr_tensor.squeeze(0).permute(1,2,0).cpu().numpy()[:,:,::-1].astype(np.uint8)

    print(f"✓ AI超分辨率完成")
    print(f"  输出尺寸: {sr_img.shape[1]} x {sr_img.shape[0]}")

    # 处理Alpha通道
    if has_alpha or alpha_original is not None:
        alpha_upscaled = cv2.resize(alpha_original, (sr_img.shape[1], sr_img.shape[0]),
                                    interpolation=cv2.INTER_LINEAR)
    else:
        alpha_upscaled = np.ones((sr_img.shape[0], sr_img.shape[1]), dtype=np.uint8) * 255

    # 合并为BGRA
    sr_img_rgba = np.dstack([sr_img, alpha_upscaled])

    # 去除背景
    print("\n正在去除背景...")
    lower_bg = np.array([200, 200, 200, 0])
    upper_bg = np.array([255, 255, 255, 255])
    mask = cv2.inRange(sr_img_rgba, lower_bg, upper_bg)
    sr_img_rgba[mask > 0] = [255, 255, 255, 0]

    # 边缘优化
    print("正在优化边缘...")
    alpha_channel = sr_img_rgba[:, :, 3]
    alpha_smooth = cv2.GaussianBlur(alpha_channel, (3, 3), 0)
    sr_img_rgba[:, :, 3] = alpha_smooth

    # 保存
    cv2.imwrite(output_path, sr_img_rgba)
    print(f"\n✓ 已保存: {output_path}")
    print(f"\n原始: {w} x {h}")
    print(f"EDSR 4倍: {sr_img_rgba.shape[1]} x {sr_img_rgba.shape[0]}")
    print("\n这是真正的AI超分辨率，通过深度学习重建细节！")

    return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("使用方法: python edsr_remove_bg.py <输入图片> [输出图片]")
        print("示例: python edsr_remove_bg.py icon.png icon_edsr_4x.png")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None

    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_edsr_4x.png"

    process_with_edsr(input_path, output_path)
