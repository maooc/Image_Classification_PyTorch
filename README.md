# Image classification with PyTorch

This is a simple convolutional neural network to classify images with PyTorch. The model has been designed to classify images using the Intel Image Classification dataset, which can be found in Kaggle [here](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). This dataset contains around 25k images (around 14k images in the Training Set, 3k in Test Set and 7k in the Prediction Set) of size 150x150 distributed under 6 categories:

- Buildings → 0
- Forest → 1
- Glacier → 2
- Mountain → 3
- Sea → 4
- Street → 5

## Download the dataset

To download the dataset you need to be registered on the Kaggle website. Once registered, you can download the dataset. Then download this repository and unzip the dataset file downloaded to the repository folder. At the end, in the repository folder you should have the next files and folders

![image](https://user-images.githubusercontent.com/71872419/199301657-64661d75-1bf0-4244-aa9e-0c7915da9a18.png)

## Train the model

When this is all done, just run the file `train.py`. You can change the hyperparameters modifying them in the code. After training the model, a new folder with the name set in the parameters will have been created.

![folder_model](https://user-images.githubusercontent.com/71872419/199301539-d31f53c7-b664-4e48-b1f6-7cde961a5bac.png)

In this folder you will find the checkpoints (saved every 10 epochs), the images showing the loss and accuracy curves along the epochs, and the text files with the values of accuracy and loss at each epoch. In addition, the checkpoint with the highest accuracy is also saved. Take a look at the example folder in the repository to see the files.

IMPORTANT: the checkpoint files are not actually checkpoints, they are just empty files as an example of what you will find after training a model.

![image](https://user-images.githubusercontent.com/71872419/199301321-5e6a7e8a-a55e-4de2-9b40-54392242d31f.png)

## Test the model

To test the model, just run the file `test.py`. You can select the checkpoint you want to make predictions setting the name in the parameters. After running this script, a new *json* file will have been created in which you can find the name of the images to be predicted along with the class predicted for each image.

![json_predicts](https://user-images.githubusercontent.com/71872419/199303151-d09c65f0-1721-49a2-b57c-c23e401d25cf.png)

---

## 🐳 Docker 部署指南

本项目支持 Docker 容器化部署，包含 FastAPI 推理服务、训练服务和自动化 CI/CD。

### 📁 项目结构

```
.
├── Dockerfile                 # Docker 镜像构建文件
├── docker-compose.yml         # Docker Compose 配置文件
├── requirements.txt           # Python 依赖
├── app.py                     # FastAPI 推理服务
├── train.py                   # 训练脚本
├── test.py                    # 测试脚本
├── ConvNet.py                 # 模型定义
├── utils.py                   # 工具函数
└── .github/workflows/         # GitHub Actions CI 配置
    └── docker-ci.yml
```

### 🚀 快速开始

#### 1. 构建 Docker 镜像

```bash
# 构建镜像
docker build -t image-classification:latest .
```

#### 2. 运行推理 API 服务

```bash
# 运行 API 服务（挂载模型检查点）
docker run -d \
  --name image-classification-api \
  -p 8000:8000 \
  -v $(pwd)/image_classification_ConvNet/checkpoints:/app/image_classification_ConvNet/checkpoints:ro \
  image-classification:latest
```

#### 3. 使用 Docker Compose（推荐）

```bash
# 启动 API 服务
docker-compose up -d api

# 查看日志
docker-compose logs -f api

# 停止服务
docker-compose down
```

### 🔧 服务说明

#### API 服务 (`api`)

- **端口**: 8000
- **功能**: 提供图像分类 REST API
- **健康检查**: `GET /health`

#### 训练服务 (`train`)

```bash
# 使用 Docker Compose 运行训练
docker-compose --profile training run --rm train

# 或使用 Docker 直接运行
docker run --rm \
  -v $(pwd)/seg_train:/app/seg_train:ro \
  -v $(pwd)/seg_test:/app/seg_test:ro \
  -v $(pwd)/image_classification_ConvNet:/app/image_classification_ConvNet \
  image-classification:latest \
  python train.py --dataset_train seg_train --dataset_val seg_test --device cpu
```

#### 批量预测服务 (`predict`)

```bash
# 使用 Docker Compose 运行批量预测
docker-compose --profile prediction run --rm predict
```

### 📡 REST API 使用指南

#### 端点列表

| 端点 | 方法 | 描述 |
|------|------|------|
| `/` | GET | 健康检查 |
| `/health` | GET | 详细健康状态 |
| `/classes` | GET | 获取支持的类别列表 |
| `/predict` | POST | 单张图像分类 |
| `/predict_batch` | POST | 批量图像分类 |

#### API 使用示例

##### 1. 健康检查

```bash
curl http://localhost:8000/health
```

响应：
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu"
}
```

##### 2. 获取类别列表

```bash
curl http://localhost:8000/classes
```

响应：
```json
{
  "classes": ["buildings", "forest", "glacier", "mountain", "sea", "street"],
  "class_indices": {
    "buildings": 0,
    "forest": 1,
    "glacier": 2,
    "mountain": 3,
    "sea": 4,
    "street": 5
  }
}
```

##### 3. 单张图像预测

```bash
# 使用 curl 上传图像
curl -X POST \
  -F "file=@/path/to/your/image.jpg" \
  http://localhost:8000/predict
```

响应：
```json
{
  "predicted_class": "mountain",
  "confidence": 0.9234,
  "probabilities": {
    "buildings": 0.0123,
    "forest": 0.0234,
    "glacier": 0.0345,
    "mountain": 0.9234,
    "sea": 0.0034,
    "street": 0.0030
  }
}
```

##### 4. Python 客户端示例

```python
import requests

# API 地址
API_URL = "http://localhost:8000"

# 健康检查
response = requests.get(f"{API_URL}/health")
print(response.json())

# 单张图像预测
with open("test_image.jpg", "rb") as f:
    files = {"file": f}
    response = requests.post(f"{API_URL}/predict", files=files)
    result = response.json()
    print(f"预测类别: {result['predicted_class']}")
    print(f"置信度: {result['confidence']:.2%}")

# 批量预测
files = [
    ("files", ("image1.jpg", open("image1.jpg", "rb"), "image/jpeg")),
    ("files", ("image2.jpg", open("image2.jpg", "rb"), "image/jpeg")),
]
response = requests.post(f"{API_URL}/predict_batch", files=files)
print(response.json())
```

### 🏗️ 镜像构建详情

Dockerfile 基于 `python:3.10-slim`，包含：

- **CPU 版本 PyTorch**: `torch==2.1.0+cpu`, `torchvision==0.16.0+cpu`
- **FastAPI**: 高性能异步 Web 框架
- **Uvicorn**: ASGI 服务器
- **系统依赖**: OpenCV、PIL 等图像处理库

### 🔄 CI/CD 自动化

项目配置了 GitHub Actions 工作流 (`.github/workflows/docker-ci.yml`)：

#### 触发条件

- Push 到 `main`, `master`, `develop` 分支
- Pull Request 到 `main`, `master` 分支

#### CI 流程

1. **代码检查**: Python 语法检查
2. **单元测试**: 模型创建和前向传播测试
3. **Docker 构建**: 构建多平台镜像
4. **Smoke 测试**: 
   - 健康检查端点测试
   - API 功能测试
   - 预测接口测试
5. **镜像推送**: 自动推送到 GitHub Container Registry

#### 使用 GitHub Container Registry 镜像

```bash
# 登录 GitHub Container Registry
echo $GITHUB_TOKEN | docker login ghcr.io -u USERNAME --password-stdin

# 拉取镜像
docker pull ghcr.io/username/image-classification-pytorch:latest

# 运行
docker run -d -p 8000:8000 ghcr.io/username/image-classification-pytorch:latest
```

### 📝 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `PYTHONUNBUFFERED` | Python 输出不缓冲 | `1` |

### 🔍 故障排查

#### 检查容器日志

```bash
docker logs image-classification-api
```

#### 进入容器调试

```bash
docker exec -it image-classification-api /bin/bash
```

#### 检查模型文件挂载

```bash
# 确认模型文件存在
ls -la image_classification_ConvNet/checkpoints/

# 检查容器内路径
docker exec image-classification-api ls -la /app/image_classification_ConvNet/checkpoints/
```

### 💡 性能优化建议

1. **批处理推理**: 使用 `/predict_batch` 端点处理多张图像
2. **模型缓存**: 模型在容器启动时加载，避免重复初始化
3. **CPU 优化**: 使用 `torch.set_num_threads()` 设置合适的线程数
4. **健康检查**: 使用 `/health` 端点监控服务状态

---

## 📄 许可证

MIT License
