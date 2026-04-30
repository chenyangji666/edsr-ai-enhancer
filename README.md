# EDSR AI 图像增强工具包

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-yellow.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey.svg)]()

> 基于 EDSR 深度学习模型的 AI 图像增强工具，支持 **4 倍超分辨率** 和 **智能去背景**，一键将模糊小图变清晰，白底变透明。

---

## 效果展示

### AI 超分辨率 4x + 去背景

| 原图                          | 处理后                          |
|:---------------------------:|:----------------------------:|
| ![原图1](screenshots/图1前.png) | ![处理后1](screenshots/图1后.png) |
| ![原图2](screenshots/图2前.png) | ![处理后2](screenshots/图2后.png) |
| ![原图3](screenshots/图3前.png) | ![处理后3](screenshots/图3后.png) |

> 左侧为原始小图，右侧为 AI 4 倍放大 + 去背景后的效果。细节由深度学习重建，非简单插值。

---

## 核心特性

- **4 倍 AI 超分辨率** — 基于 EDSR 深度学习模型，智能重建图像细节
- **智能去背景** — 自动识别白色/浅色背景并转为透明
- **GPU 加速** — 支持 NVIDIA CUDA，大图分块处理避免显存溢出
- **多种使用方式** — 图形界面 / 右键菜单 / 命令行
- **拖拽支持** — 直接拖拽图片到窗口即可处理

---

## 快速开始

### 1. 安装依赖

```bash
# 安装 PyTorch（CUDA 版本，推荐）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
pip install -r requirements.txt
```

### 2. 下载模型

下载 EDSR 模型权重文件（约 6MB），放到 `models/` 目录：

```
项目目录/
├── models/
│   └── edsr_baseline_x4-6b446fab.pt   ← 放这里
├── EDSR_GUI_Perfect.py
└── ...
```

**下载方式：**

1. 访问 [EDSR-PyTorch 官方仓库](https://github.com/sanghyun-son/EDSR-PyTorch)
2. 在 Release 或 pretrained_models 中下载 `edsr_baseline_x4-6b446fab.pt`
3. 在项目根目录创建 `models/` 文件夹，将模型文件放入

> 如果没有 GPU，程序会自动切换到 CPU 模式（速度较慢但可用）

### 3. 运行

```bash
# 启动图形界面
python EDSR_GUI_Perfect.py

# 或双击启动
启动EDSR.bat
```

---

## 使用方法

### 方式一：图形界面（推荐）

```bash
python EDSR_GUI_Perfect.py
```

- 拖拽图片到窗口，或点击"选择图片"按钮
- 勾选"去除背景"可同时去背景
- 处理完成后自动打开输出文件夹

### 方式二：右键菜单

```bash
# 自动生成注册表文件并导入
python setup_right_click.py
```

设置完成后，右键任意图片 → 选择"用EDSR AI增强"即可。

### 方式三：命令行

```bash
# EDSR AI 超分辨率 + 去背景
python edsr_remove_bg.py input.png output.png

# 纯去背景（快速，无需 AI 模型）
python remove_bg.py input.png --enhance --scale 2
```

**remove_bg.py 参数：**
| 参数 | 说明 |
|------|------|
| `--enhance, -e` | 增强清晰度（锐化 + 对比度） |
| `--scale N, -s N` | 放大 N 倍（2 或 4，使用双三次插值） |

---

## 项目结构

```
EDSR_工具包/
├── EDSR_GUI_Perfect.py        # GUI 主程序
├── edsr_remove_bg.py          # 命令行：EDSR AI 超分 + 去背景
├── remove_bg.py               # 命令行：纯去背景（快速）
├── setup_right_click.py       # 一键配置右键菜单
├── 启动EDSR.bat               # Windows 启动脚本
├── requirements.txt           # Python 依赖
├── assets/                    # 图标资源
│   ├── edsr_icon.ico
│   └── edsr_icon.png
├── screenshots/               # 效果对比图
│   ├── 图1前.png / 图1后.png
│   ├── 图2前.png / 图2后.png
│   └── 图3前.png / 图3后.png
├── models/                    # 模型权重（需自行下载）
│   └── edsr_baseline_x4-6b446fab.pt
├── LICENSE                    # MIT 许可证
└── README.md                  # 本文件
```

---

## 系统要求

| 项目      | 要求                              |
| ------- | ------------------------------- |
| 操作系统    | Windows 7 / 10 / 11             |
| Python  | 3.10 或更高版本                      |
| PyTorch | 2.0+ （推荐 CUDA 版本）               |
| 显卡      | NVIDIA GPU（推荐 RTX 系列），支持 CPU 回退 |
| 显存      | 2GB+（大图建议 4GB+）                 |

---

## 常见问题

**Q: 显示 "找不到模型文件"？**
A: 请确保已下载 `edsr_baseline_x4-6b446fab.pt` 并放到 `models/` 目录下。

**Q: 显示 "CUDA out of memory"？**
A: 图片太大导致显存不足。GUI 版本已自动分块处理，如果仍然报错，可以先缩小图片再处理。

**Q: 处理速度很慢？**
A: 检查是否使用 GPU。启动后状态栏应显示"就绪（GPU）"。如果显示"就绪（CPU）"，说明 CUDA 未正确安装。

**Q: 右键菜单不见了？**
A: 重新运行 `python setup_right_click.py`。

**Q: CPU 模式下能用吗？**
A: 可以，但速度会慢很多。AI 超分辨率在 CPU 上处理一张小图可能需要 10-30 秒。

---

## 免责声明

1. 本项目以"现状"（AS IS）提供，不附带任何明示或暗示的担保。
2. 作者不对因使用本项目而产生的任何直接或间接损害承担责任。
3. 本项目使用的 EDSR 模型基于 [MIT 许可证](https://github.com/sanghyun-son/EDSR-PyTorch) 发布。
4. 使用本项目即表示您已阅读并同意本免责声明。

---

## 许可证

本项目基于 [MIT 许可证](LICENSE) 开源。

---

**版本**: v1.0
**更新日期**: 2026-04-29
**Powered by**: EDSR AI
