"""
FastAPI REST API for Image Classification
提供图像分类推理服务
"""

import os
import io
import json
import torch
import numpy as np
import torch.nn as nn
from PIL import Image
from typing import List, Dict
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from torchvision.transforms import transforms
from ConvNet import ConvNet

# 初始化 FastAPI 应用
app = FastAPI(
    title="Image Classification API",
    description="基于 PyTorch ConvNet 的图像分类服务",
    version="1.0.0"
)

# 类别映射（Intel 图像数据集的 6 个类别）
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

# 设备配置（Docker 中使用 CPU）
device = torch.device("cpu")

# 图像预处理
transformer = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# 全局模型变量
model = None
model_loaded_successfully = False


class PredictionResponse(BaseModel):
    """预测响应模型"""
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]


class HealthResponse(BaseModel):
    """健康检查响应模型"""
    status: str
    model_loaded: bool
    device: str
    message: str = ""


def load_model():
    """加载预训练模型，返回是否成功加载有效模型"""
    global model, model_loaded_successfully

    # 模型配置
    num_classes = len(CLASSES)
    model = ConvNet(num_classes=num_classes).to(device)

    # 尝试加载最佳模型检查点
    checkpoint_paths = [
        "image_classification_ConvNet/checkpoints/checkpoint_18_best.pth",
        "image_classification_ConvNet/checkpoints/checkpoint_10.pth",
        "image_classification_ConvNet/checkpoints/checkpoint_0.pth",
        "checkpoints/checkpoint_18_best.pth",
        "checkpoints/checkpoint_10.pth",
        "checkpoints/checkpoint_0.pth",
    ]

    loaded = False
    for checkpoint_path in checkpoint_paths:
        if os.path.exists(checkpoint_path):
            try:
                state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
                model.load_state_dict(state_dict)
                print(f"✓ Model loaded from {checkpoint_path}")
                loaded = True
                break
            except Exception as e:
                print(f"✗ Failed to load from {checkpoint_path}: {e}")
                continue

    if loaded:
        model_loaded_successfully = True
        print("✓ Model loaded successfully and ready for inference")
    else:
        model_loaded_successfully = False
        print("✗ Warning: No valid checkpoint found. Model is NOT ready for inference.")

    model.eval()
    return loaded


@app.on_event("startup")
async def startup_event():
    """应用启动时加载模型"""
    load_model()


@app.get("/", response_model=HealthResponse)
async def root():
    """根路径 - 健康检查
    
    只有在成功加载有效模型时才返回 healthy 状态
    """
    if model_loaded_successfully:
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            device=str(device),
            message="Service is ready for inference"
        )
    else:
        return HealthResponse(
            status="unhealthy",
            model_loaded=False,
            device=str(device),
            message="Model not loaded - service unavailable for inference"
        )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查端点
    
    只有在成功加载有效模型时才返回 healthy 状态
    """
    if model_loaded_successfully:
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            device=str(device),
            message="Service is ready for inference"
        )
    else:
        # 返回 503 状态码表示服务不可用
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "model_loaded": False,
                "device": str(device),
                "message": "Model not loaded - service unavailable for inference"
            }
        )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(..., description="要分类的图像文件 (JPG/PNG)")):
    """
    图像分类预测接口

    - **file**: 上传的图像文件 (支持 JPG, PNG 格式)
    - **返回**: 预测类别、置信度和各类别概率
    """
    # 检查模型是否成功加载
    if not model_loaded_successfully:
        raise HTTPException(
            status_code=503,
            detail="Service unavailable: Model not loaded. Please ensure a valid checkpoint is mounted."
        )

    # 验证文件类型
    allowed_types = ["image/jpeg", "image/jpg", "image/png"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {file.content_type}. 请上传 JPG 或 PNG 格式的图像。"
        )

    try:
        # 读取图像文件
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        # 转换为 RGB（处理 RGBA 或灰度图像）
        if image.mode != "RGB":
            image = image.convert("RGB")

        # 预处理图像
        image_tensor = torch.unsqueeze(transformer(image), dim=0)
        image_tensor = image_tensor.to(device)

        # 推理
        with torch.no_grad():
            predictions = model(image_tensor)

        # Softmax 获取概率
        softmax = nn.Softmax(dim=1)
        probabilities = softmax(predictions)
        probabilities = torch.squeeze(probabilities)
        probabilities_np = probabilities.cpu().numpy()

        # 获取预测结果
        max_index = np.argmax(probabilities_np)
        predicted_class = CLASSES[max_index]
        confidence = float(probabilities_np[max_index])

        # 构建概率字典
        prob_dict = {
            cls: float(prob) for cls, prob in zip(CLASSES, probabilities_np)
        }

        return PredictionResponse(
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities=prob_dict
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@app.post("/predict_batch")
async def predict_batch(files: List[UploadFile] = File(..., description="批量图像文件")):
    """
    批量图像分类预测接口

    - **files**: 上传的多个图像文件
    - **返回**: 每个图像的预测结果列表
    """
    results = []

    for file in files:
        try:
            # 验证文件类型
            allowed_types = ["image/jpeg", "image/jpg", "image/png"]
            if file.content_type not in allowed_types:
                results.append({
                    "filename": file.filename,
                    "error": f"不支持的文件类型: {file.content_type}"
                })
                continue

            # 读取图像
            contents = await file.read()
            image = Image.open(io.BytesIO(contents))

            if image.mode != "RGB":
                image = image.convert("RGB")

            # 预处理
            image_tensor = torch.unsqueeze(transformer(image), dim=0)
            image_tensor = image_tensor.to(device)

            # 推理
            with torch.no_grad():
                predictions = model(image_tensor)

            # 获取概率
            softmax = nn.Softmax(dim=1)
            probabilities = softmax(predictions)
            probabilities = torch.squeeze(probabilities)
            probabilities_np = probabilities.cpu().numpy()

            max_index = np.argmax(probabilities_np)
            predicted_class = CLASSES[max_index]
            confidence = float(probabilities_np[max_index])

            prob_dict = {
                cls: float(prob) for cls, prob in zip(CLASSES, probabilities_np)
            }

            results.append({
                "filename": file.filename,
                "predicted_class": predicted_class,
                "confidence": confidence,
                "probabilities": prob_dict
            })

        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e)
            })

    return {"results": results}


@app.get("/classes")
async def get_classes():
    """获取支持的类别列表"""
    return {
        "classes": CLASSES,
        "class_indices": {cls: idx for idx, cls in enumerate(CLASSES)}
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
