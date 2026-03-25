# 使用官方 Python 3.10 CPU 镜像作为基础
FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖（包括 curl 用于健康检查）
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 先单独安装 CPU 版本的 PyTorch（明确指定 CPU 版本）
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 复制依赖文件
COPY requirements.txt .

# 安装其他 Python 依赖（排除 torch 和 torchvision）
RUN pip install --no-cache-dir \
    numpy \
    Pillow \
    matplotlib \
    configargparse \
    fastapi \
    uvicorn[standard] \
    python-multipart \
    pytest \
    requests

# 复制项目代码
COPY ConvNet.py .
COPY utils.py .
COPY train.py .
COPY test.py .
COPY app.py .

# 创建模型目录
RUN mkdir -p /app/image_classification_ConvNet/checkpoints

# 暴露 API 端口
EXPOSE 8000

# 默认运行 API 服务
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
