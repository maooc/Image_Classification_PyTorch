# Image classification with PyTorch
This is a simple convolutional neural network to classify images with PyTorch. The model has been designed to classify images using the Intel Image Classification dataset, which can be found in Kaggle [here](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). This dataset contains around 25k images (around 14k images in the Training Set, 3k in Test Set and 7k in the Prediction Set) of size 150x150 distributed under 6 categories:

- Buildings → 0,
- Forest → 1,
- Glacier → 2,
- Mountain → 3,
- Sea → 4,
- Street → 5

## Download the dataset
To download the dataset you need to be registered on the Kaggle website. Once registered, you can download the dataset. Then download this repository and unzip the dataset file downloaded to the repository folder. At the end, in the repository folder you should have the next files and folders

![image](https://user-images.githubusercontent.com/71872419/199301657-64661d75-1bf0-4244-aa9e-0c7915da9a18.png)

## Train the model
When this is all done, just run the file ```train.py```. You can change the hyperparameters modifying them in the code. After training the model, a new folder with the name set in the parameters will have been created.

![folder_model](https://user-images.githubusercontent.com/71872419/199301539-d31f53c7-b664-4e48-b1f6-7cde961a5bac.png)

In this folder you will find the checkpoints (saved every 10 epochs), the images showing the loss and accuracy curves along the epochs, and the text files with the values of accuracy and loss at each epoch. In addition, the checkpoint with the highest accuracy is also saved. Take a look at the example folder in the repository to see the files.

IMPORTANT: the checkpoint files are not actually checkpoints, they are just empty files as an example of what you will find after training a model.

![image](https://user-images.githubusercontent.com/71872419/199301321-5e6a7e8a-a55e-4de2-9b40-54392242d31f.png)

## Test the model
To test the model, just run the file ```test.py```. You can select the checkpoint you want to make predictions setting the name in the parameters. After running this script, a new *json* file will have been created in which you can find the name of the images to be predicted along with the class predicted for each image.

![json_predicts](https://user-images.githubusercontent.com/71872419/199303151-d09c65f0-1721-49a2-b57c-c23e401d25cf.png)

---

## 🐳 Docker 部署

本项目支持 Docker 容器化部署，包含 CPU 版本的 PyTorch 和 FastAPI 推理服务。

### 构建 Docker 镜像

```bash
docker build -t image-classification .
```

### 运行 Docker 容器

#### 1. 直接运行测试脚本
```bash
docker run --rm \
  -v $(pwd)/seg_pred:/app/seg_pred:ro \
  -v $(pwd)/image_classification_ConvNet:/app/image_classification_ConvNet:ro \
  image-classification
```

#### 2. 启动 FastAPI 推理服务
```bash
docker run --rm -p 8000:8000 \
  -v $(pwd)/image_classification_ConvNet:/app/image_classification_ConvNet:ro \
  image-classification uvicorn app:app --host 0.0.0.0 --port 8000
```

#### 3. 使用 docker-compose 启动（推荐）
```bash
# 启动推理 API 服务
docker-compose up -d api

# 查看服务状态
docker-compose ps

# 查看日志
docker-compose logs -f api
```

---

## 🚀 FastAPI 推理服务

### API 接口文档

启动服务后，访问以下地址查看交互式 API 文档：

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### 接口说明

#### 健康检查
```bash
GET /health
```

响应示例：
```json
{
  "status": "healthy",
  "message": "服务运行正常"
}
```

#### 图像分类预测
```bash
POST /predict
```

**请求参数：**
- `file`: 图像文件（支持 JPG/PNG 格式）

**使用 curl 测试：**
```bash
curl -X POST -F "file=@./seg_pred/1000.jpg" http://localhost:8000/predict
```

**使用 Python 测试：**
```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("./seg_pred/1000.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

**响应示例：**
```json
{
  "filename": "1000.jpg",
  "predicted_class": "sea",
  "probability": 0.9876,
  "class_probabilities": {
    "buildings": 0.0012,
    "forest": 0.0005,
    "glacier": 0.0054,
    "mountain": 0.0032,
    "sea": 0.9876,
    "street": 0.0021
  }
}
```

---

## 📦 使用 Docker 进行训练

```bash
# 使用 docker-compose 启动训练
docker-compose run train

# 或直接使用 docker run
docker run --rm \
  -v $(pwd)/seg_train:/app/seg_train:ro \
  -v $(pwd)/seg_test:/app/seg_test:ro \
  -v $(pwd)/image_classification_ConvNet:/app/image_classification_ConvNet \
  image-classification python train.py --device cpu --batch_size 32 --num_epochs 20
```

---

## 🔧 GitHub Actions CI/CD

项目包含 GitHub Actions CI 配置，在推送代码时会自动：

1. 构建 Docker 镜像
2. 运行代码质量检查（flake8）
3. 执行烟雾测试（模型加载测试和 API 测试）

查看配置文件: `.github/workflows/ci.yml`
