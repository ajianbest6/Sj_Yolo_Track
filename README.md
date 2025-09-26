<h1 align="center" style="font-family: 'Courier New', monospace; 
          font-size: 48px; 
          color: #00f0ff; 
          padding: 10px; 
          border-radius: 8px; 
          text-shadow: 2px 2px 6px #0ff; 
          letter-spacing: 8px; 
          margin: 0;">
  Sj_Yolo_Track
</h1>

### 演示 demo

![演示demo](resource/imgs/demo.gif)

### 1. 项目结构目录

```
Sj_Yolo_Track/
├── .venv/                  # uv 虚拟环境
├── datasets/               # 数据集目录
│   └── your_datasets       # 你的数据集
├── notebook/               # Jupyter Notebook目录
├── resource/               # 图片文档目录
│   ├── docs/               # 文档目录
│   ├── imgs/               # 图片目录
├── source/                 # 资源存储目录
│   ├── model/              # 模型存储目录
│   └── video/              # 视频存储目录
├── src/                    # 源代码目录
│   ├── output/             # 文件输出目录
│   ├── runs/               # 模型训练目录
│   ├── supervision/        # supervision 源码
│   ├── trackers/           # trackers 源码
│   ├── ultralytics/        # ultralytics 源码
│   └── utils/              # 测试工具目录
├── .gitignore              # git 忽略文件
├── .python-version         # uv python 环境版本
├── LICENSE                 # 开源许可证
├── pyproject.toml          # uv 依赖库
├── README.md               # 项目说明文档
├── requirements.txt        # pip 依赖库
└── uv.lock                 # uv 依赖库锁定文件
```

### 2. 源码地址

[supervision](https://github.com/roboflow/supervision) | [trackers](https://github.com/roboflow/trackers) | [ultralytics](https://github.com/ultralytics/ultralytics)

### 3. 安装环境

#### 3.1 Anconda

##### 3.1.1 创建虚拟环境

```bash
conda create -n vision python=3.9
conda activate vision
```

##### 3.1.2 安装必要库

```bash
# 查看虚拟环境 pip 位置，防止库安装到本地环境
which pip  # Linux
where pip  # Windows
/home/h/anaconda3/envs/vision/bin/pip -r requirements.txt

# 选择性安装(推荐)
/home/h/anaconda3/envs/vision/bin/pip install torch==2.7.1 torchvision==0.22.1 ipykernel

# 阿里云链接
-i http://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
```

#### 3.2 UV

```bash
# 全部安装
uv sync --all-extras

# 太慢加上阿里云链接
uv sync --all-extras --default-index "https://mirrors.aliyun.com/pypi/simple"

# 选择性安装(推荐)
uv add torch==2.7.1 torchvision==0.22.1 ipykernel

# 激活虚拟环境
source .venv/bin/activate
```

### 4. 快速开始

```bash
cd src
python -m utils.pyqt6.login
```

### 5. 功能进度

```
# 支持功能(Linux 22.04)
自定义训练(基于ultralytics)
YOLO模型剪枝
模型热力图(待完善)
模型FPS检测
检测追踪(支持Byte-Sort, Deepsort, BoT-Sort检测器)
Pyqt6部署(YOLO检测+追踪器)
Gradio网页部署(待完善，问题在于不能像qt6那样实时更新)
```

### 6. 问题

#### 6.1 下载 flash_attn 加速库
```bash
# 下载地址(找到适合 torch cuda python 版本)
https://github.com/Dao-AILab/flash-attention/releases/

# 安装
uv pip install flash_attn-2.7.3+cu12torch2.6cxx11abiTRUE-cp39-cp39-linux_x86_64.whl
# 3.10 -> flash_attn-2.8.2+cu12torch2.7cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# 测试是否安装成功
cd src
python -m ultralytics/nn/v100/MHCol_attn.py

# 未出现以下输出代表安装成功
FlashAttention is not available on this device. Using scaled_dot_product_attention instead.
```

#### 6.2 PyQt6 缺少系统依赖库

终端输出类似：

```bash
qt.qpa.plugin: From 6.5.0, xcb-cursor0 or libxcb-cursor0 is needed to load the Qt xcb platform plugin.
qt.qpa.plugin: Could not load the Qt platform plugin "xcb" in "/home/h/anaconda3/envs/trackers/lib/python3.9/site-packages/cv2/qt/plugins" even though it was found.
This application failed to start because no Qt platform plugin could be initialized. Reinstalling the application may fix this problem.

Available platform plugins are: wayland-egl, offscreen, vkkhrdisplay, minimal, minimalegl, xcb, eglfs, linuxfb, vnc, wayland.
```

解决方案

```bash
sudo apt install libxcb-cursor0 libxcb-xinerama0 libxcb-xkb1 libxkbcommon-x11-0 libxcb1 libxcb-util1 libxcb-icccm4 libxcb-keysyms1 libxcb-randr0 libxcb-image0 libxcb-shm0 libxcb-render-util0 libxcb-shape0 libxcb-sync1 libxcb-xfixes0
```

#### 6.3 gradio 库组件

下载组件(如果下载不了，组件在 **SJ_PROJECTS/source/module** 下)

```bash
# 选择以下一种方式
wget https://cdn-media.huggingface.co/frpc-gradio-0.3/frpc_linux_amd64 -O frpc_linux_amd64_v0.3
cd source/module/

# 复制并授权到 .cache/huggingface/gradio/frpc 目录下
mkdir -p /home/xxx/.cache/huggingface/gradio/frpc
mv frpc_linux_amd64_v0.3 /home/xxx/.cache/huggingface/gradio/frpc/frpc_linux_amd64_v0.3
chmod +x /home/xxx/.cache/huggingface/gradio/frpc/frpc_linux_amd64_v0.3
```
