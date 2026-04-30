"""EDSR AI超分辨率 + 去背景 - 极简美化版"""
import cv2
import torch
import torch.nn as nn
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinterdnd2 import DND_FILES, TkinterDnD
import threading
import sys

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

class EDSRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("EDSR AI 图像增强")
        self.root.geometry("480x520")
        self.root.configure(bg="#FAFAFA")
        self.root.resizable(False, False)

        # 模型路径
        if getattr(sys, 'frozen', False):
            base_path = os.path.dirname(sys.executable)
        else:
            base_path = os.path.dirname(os.path.abspath(__file__))

        self.model_path = os.path.join(base_path, "models", "edsr_baseline_x4-6b446fab.pt")

        self.model = None
        self.device = None

        # 输出目录
        desktop = os.path.join(os.path.expanduser("~"), "Desktop")
        self.output_dir = os.path.join(desktop, "EDSR_Output")
        os.makedirs(self.output_dir, exist_ok=True)

        self.setup_ui()
        self.load_model()

        # 如果从命令行传入了图片路径，自动处理
        if len(sys.argv) > 1:
            img_path = sys.argv[1]
            if os.path.exists(img_path) and img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                self.root.after(500, lambda: self.process_image(img_path))

    def setup_ui(self):
        # 顶部渐变标题栏
        header = tk.Canvas(self.root, height=90, bg="#1976D2", highlightthickness=0)
        header.pack(fill=tk.X)

        # 渐变效果
        for i in range(90):
            color_val = int(25 + i * 0.6)
            color = f"#{color_val:02x}{118 + int(i * 0.35):02x}{210:02x}"
            header.create_line(0, i, 480, i, fill=color)

        # 标题
        header.create_text(
            240, 32,
            text="EDSR AI 图像增强",
            font=("Microsoft YaHei UI", 24, "bold"),
            fill="white"
        )

        # 副标题
        header.create_text(
            240, 65,
            text="4倍超分辨率 · 智能去背景 · GPU加速",
            font=("Microsoft YaHei UI", 11),
            fill="#E3F2FD"
        )

        # 主容器
        main = tk.Frame(self.root, bg="#FAFAFA")
        main.pack(fill=tk.BOTH, expand=True, padx=20, pady=15)

        # 拖拽区域
        drop_card = tk.Frame(main, bg="white", relief=tk.FLAT)
        drop_card.pack(pady=(0, 12))

        self.drop_canvas = tk.Canvas(
            drop_card,
            width=440,
            height=160,
            bg="white",
            highlightthickness=0
        )
        self.drop_canvas.pack(padx=2, pady=2)

        # 虚线边框
        self.drop_canvas.create_rectangle(
            12, 12, 428, 148,
            outline="#1976D2",
            width=2,
            dash=(8, 4)
        )

        # 图标
        self.drop_canvas.create_text(
            220, 60,
            text="📁",
            font=("Segoe UI Emoji", 42)
        )

        # 主文字
        self.drop_canvas.create_text(
            220, 110,
            text="拖拽图片到这里",
            font=("Microsoft YaHei UI", 15, "bold"),
            fill="#212121"
        )

        # 副文字
        self.drop_canvas.create_text(
            220, 133,
            text="支持 PNG / JPG / BMP",
            font=("Microsoft YaHei UI", 10),
            fill="#757575"
        )

        # 绑定拖拽
        self.drop_canvas.drop_target_register(DND_FILES)
        self.drop_canvas.dnd_bind('<<Drop>>', self.on_drop)

        # 按钮容器
        btn_frame = tk.Frame(main, bg="#FAFAFA")
        btn_frame.pack(pady=(0, 12))

        # 选择文件按钮
        self.select_btn = tk.Button(
            btn_frame,
            text="📂  选择图片",
            font=("Microsoft YaHei UI", 12, "bold"),
            bg="#1976D2",
            fg="white",
            activebackground="#1565C0",
            activeforeground="white",
            relief=tk.FLAT,
            padx=25,
            pady=10,
            cursor="hand2",
            command=self.select_file
        )
        self.select_btn.pack(side=tk.LEFT, padx=4)

        # 打开文件夹按钮
        self.folder_btn = tk.Button(
            btn_frame,
            text="📁  输出文件夹",
            font=("Microsoft YaHei UI", 12, "bold"),
            bg="#43A047",
            fg="white",
            activebackground="#388E3C",
            activeforeground="white",
            relief=tk.FLAT,
            padx=25,
            pady=10,
            cursor="hand2",
            command=self.open_output_folder
        )
        self.folder_btn.pack(side=tk.LEFT, padx=4)

        # 去背景选项
        option_frame = tk.Frame(main, bg="#FAFAFA")
        option_frame.pack(pady=(8, 0))

        self.remove_bg_var = tk.BooleanVar(value=True)
        self.remove_bg_check = tk.Checkbutton(
            option_frame,
            text="去除背景",
            variable=self.remove_bg_var,
            font=("Microsoft YaHei UI", 11),
            bg="#FAFAFA",
            fg="#212121",
            activebackground="#FAFAFA",
            selectcolor="white",
            cursor="hand2"
        )
        self.remove_bg_check.pack()

        # 进度条
        style = ttk.Style()
        style.theme_use('clam')
        style.configure(
            "Elegant.Horizontal.TProgressbar",
            troughcolor='#E0E0E0',
            background='#1976D2',
            bordercolor='white',
            lightcolor='#1976D2',
            darkcolor='#1976D2',
            thickness=6
        )

        self.progress = ttk.Progressbar(
            main,
            length=440,
            mode='indeterminate',
            style="Elegant.Horizontal.TProgressbar"
        )
        self.progress.pack(pady=(0, 8))

        # 状态标签
        self.status = tk.Label(
            main,
            text="● 就绪",
            font=("Microsoft YaHei UI", 12),
            fg="#43A047",
            bg="#FAFAFA"
        )
        self.status.pack(pady=(0, 8))

        # 版本信息
        version = tk.Label(
            main,
            text="v1.0 · Powered by EDSR AI",
            font=("Microsoft YaHei UI", 9),
            bg="#FAFAFA",
            fg="#9E9E9E"
        )
        version.pack()

    def load_model(self):
        try:
            self.status.config(text="● 加载AI模型中...", fg="#FF6F00")
            self.root.update()

            if not os.path.exists(self.model_path):
                raise Exception(
                    f"找不到模型文件\n\n"
                    f"请将 edsr_baseline_x4-6b446fab.pt 放到以下目录：\n"
                    f"{os.path.join(base_path, 'models')}\n\n"
                    f"模型下载：https://github.com/sanghyun-son/EDSR-PyTorch"
                )

            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model = EDSROfficial(16, 64, 4).to(self.device)
            state = torch.load(self.model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.model.eval()

            device_name = "GPU" if torch.cuda.is_available() else "CPU"
            self.status.config(text=f"● 就绪（{device_name}）", fg="#43A047")
        except Exception as e:
            messagebox.showerror("错误", f"模型加载失败:\n{str(e)}")
            self.status.config(text="● 加载失败", fg="#D32F2F")

    def on_drop(self, event):
        files = self.root.tk.splitlist(event.data)
        for f in files:
            f = f.strip('{}')
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                self.process_image(f)
                break

    def select_file(self):
        f = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp"), ("所有", "*.*")]
        )
        if f:
            self.process_image(f)

    def process_tiles(self, img, tile_size, overlap):
        """分块处理大图，避免显存溢出"""
        h, w = img.shape[:2]
        scale = 4
        out_h, out_w = h * scale, w * scale
        output = np.zeros((out_h, out_w, 3), dtype=np.uint8)

        for y in range(0, h, tile_size - overlap):
            for x in range(0, w, tile_size - overlap):
                y_end = min(y + tile_size, h)
                x_end = min(x + tile_size, w)
                tile = img[y:y_end, x:x_end]

                with torch.no_grad():
                    t = torch.from_numpy(tile[:,:,::-1].copy()).permute(2,0,1).unsqueeze(0).float().to(self.device)
                    sr = self.model(t).clamp(0, 255)
                    sr_tile = sr.squeeze(0).permute(1,2,0).cpu().numpy()[:,:,::-1].astype(np.uint8)

                out_y, out_x = y * scale, x * scale
                out_y_end, out_x_end = out_y + sr_tile.shape[0], out_x + sr_tile.shape[1]
                output[out_y:out_y_end, out_x:out_x_end] = sr_tile

                torch.cuda.empty_cache()

        return output

    def process_image(self, path):
        threading.Thread(target=self._process, args=(path,), daemon=True).start()

    def _process(self, path):
        try:
            self.progress.start(8)
            name = os.path.basename(path)
            self.status.config(text=f"● 处理中: {name}", fg="#FF6F00")
            self.root.update()

            # 读取
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise Exception("无法读取图片")

            # 处理alpha
            alpha_orig = None
            if len(img.shape) == 3 and img.shape[2] == 4:
                alpha_orig = img[:, :, 3]
                a = img[:,:,3:4].astype(np.float32)/255.0
                rgb = (img[:,:,:3].astype(np.float32)*a + 255*(1-a)).astype(np.uint8)
            else:
                rgb = img[:, :, :3]

            h, w = rgb.shape[:2]

            # AI超分 4x（分块处理避免显存溢出）
            self.status.config(text="● AI超分辨率（4倍）...", fg="#FF6F00")
            self.root.update()

            tile_size = 512
            overlap = 32
            sr_img = self.process_tiles(rgb, tile_size, overlap)

            # Alpha
            if alpha_orig is not None:
                alpha_up = cv2.resize(alpha_orig, (sr_img.shape[1], sr_img.shape[0]), interpolation=cv2.INTER_LINEAR)
            else:
                alpha_up = np.ones((sr_img.shape[0], sr_img.shape[1]), dtype=np.uint8) * 255

            rgba = np.dstack([sr_img, alpha_up])

            # 去背景（可选）
            if self.remove_bg_var.get():
                self.status.config(text="● 去除背景...", fg="#FF6F00")
                self.root.update()

                mask = cv2.inRange(rgba, np.array([200,200,200,0]), np.array([255,255,255,255]))
                rgba[mask > 0] = [255, 255, 255, 0]

                # 边缘优化
                alpha_ch = rgba[:, :, 3]
                alpha_smooth = cv2.GaussianBlur(alpha_ch, (3, 3), 0)
                rgba[:, :, 3] = alpha_smooth

            # 保存
            base = os.path.splitext(os.path.basename(path))[0]
            suffix = "_EDSR_4x_NoBG" if self.remove_bg_var.get() else "_EDSR_4x"
            out = os.path.join(self.output_dir, f"{base}{suffix}.png")
            cv2.imwrite(out, rgba)

            self.progress.stop()
            self.status.config(text=f"● 完成！{w}×{h} → {rgba.shape[1]}×{rgba.shape[0]}", fg="#43A047")

            messagebox.showinfo(
                "✓ 完成",
                f"处理成功！\n\n原始: {w}×{h}\n输出: {rgba.shape[1]}×{rgba.shape[0]}\n\n已保存到桌面 EDSR_Output 文件夹"
            )
            self.open_output_folder()

        except Exception as e:
            self.progress.stop()
            self.status.config(text="● 失败", fg="#D32F2F")
            messagebox.showerror("错误", f"处理失败:\n{str(e)}")

    def open_output_folder(self):
        if os.path.exists(self.output_dir):
            os.startfile(self.output_dir)

if __name__ == "__main__":
    root = TkinterDnD.Tk()
    app = EDSRApp(root)
    root.mainloop()
