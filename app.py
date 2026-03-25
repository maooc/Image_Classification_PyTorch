import os
import io
import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from torchvision.transforms import transforms
from ConvNet import ConvNet

# 初始化 FastAPI 应用
app = FastAPI(title="Intel Image Classification API", 
              description="基于 PyTorch 的 Intel 图像分类 API",
              version="1.0.0")

# 全局变量
MODEL_DIR = "image_classification_ConvNet/checkpoints/"
MODEL_FILENAME = "checkpoint_18_best.pth"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)
CLASSES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
DEVICE = torch.device("cpu")

# 图像预处理
transformer = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# 使用一个状态字典来存储状态，避免导入时的拷贝问题
_model_state = {
    'model': None,
    'model_loaded': False,           # 模型对象已创建（包括随机初始化）
    'valid_model_loaded': False,     # 有效模型权重已加载（非随机初始化）
    'load_error': None
}

def get_model():
    """获取当前加载的模型"""
    return _model_state['model']

def is_model_loaded():
    """检查模型是否已加载（包括随机初始化）"""
    return _model_state['model_loaded']

def is_valid_model_loaded():
    """检查是否加载了有效模型（非随机初始化）"""
    return _model_state['valid_model_loaded']

def get_load_error():
    """获取加载错误信息"""
    return _model_state['load_error']

def initialize_model():
    """初始化并返回一个新模型，支持容错的模型加载函数"""
    try:
        # 检查模型文件是否存在
        if not os.path.exists(MODEL_PATH):
            error_msg = f"模型文件不存在: {MODEL_PATH}"
            print(f"警告: {error_msg}")
            print("创建随机初始化模型作为后备...")
            _model_state['model'] = ConvNet(num_classes=len(CLASSES)).to(DEVICE)
            _model_state['model'].eval()
            _model_state['model_loaded'] = True
            _model_state['valid_model_loaded'] = False
            _model_state['load_error'] = "使用随机初始化模型 - 模型文件不存在"
            return True
        
        # 检查模型文件大小
        if os.path.getsize(MODEL_PATH) < 1024:  # 小于1KB
            print("模型文件太小，可能是空文件，使用随机初始化模型...")
            _model_state['model'] = ConvNet(num_classes=len(CLASSES)).to(DEVICE)
            _model_state['model'].eval()
            _model_state['model_loaded'] = True
            _model_state['valid_model_loaded'] = False
            _model_state['load_error'] = "使用随机初始化模型 - 模型文件为空"
            return True
        
        # 尝试加载模型
        _model_state['model'] = ConvNet(num_classes=len(CLASSES)).to(DEVICE)
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        _model_state['model'].load_state_dict(state_dict)
        _model_state['model'].eval()
        _model_state['model_loaded'] = True
        _model_state['valid_model_loaded'] = True
        _model_state['load_error'] = None
        print(f"有效模型加载成功: {MODEL_PATH}")
        return True
    except Exception as e:
        error_msg = f"模型加载失败: {str(e)}"
        print(error_msg)
        _model_state['load_error'] = error_msg
        # 使用随机初始化模型作为后备
        try:
            _model_state['model'] = ConvNet(num_classes=len(CLASSES)).to(DEVICE)
            _model_state['model'].eval()
            _model_state['model_loaded'] = True
            _model_state['valid_model_loaded'] = False
            return True
        except:
            return False

# 启动时加载模型
@app.on_event("startup")
async def load_model():
    initialize_model()

# 健康检查接口
@app.get("/health")
async def health_check():
    if not is_model_loaded():
        return {"status": "unhealthy", "message": "模型未加载", "error": get_load_error()}
    
    if not is_valid_model_loaded():
        return {
            "status": "degraded", 
            "message": "服务降级运行",
            "model_status": get_load_error() or "使用随机初始化模型",
            "warning": "未加载有效模型权重，预测结果不可靠"
        }
    
    return {
        "status": "healthy", 
        "message": "服务运行正常",
        "model_status": "已加载有效模型"
    }

# 预测接口
@app.post("/predict", summary="图像分类预测")
async def predict(file: UploadFile = File(...)):
    """
    上传图像文件进行分类预测
    
    - **file**: 图像文件 (支持 JPG, PNG 等格式)
    - 返回: 预测类别、概率和各类别概率分布
    """
    if not is_model_loaded() or get_model() is None:
        raise HTTPException(status_code=500, detail=f"模型未加载: {get_load_error()}")
    
    # 验证文件类型
    allowed_types = ["image/jpeg", "image/png", "image/jpg"]
    content_type = file.content_type or ""
    if not any(t in content_type.lower() for t in allowed_types + ["application/octet-stream"]):
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {file.content_type}。只支持 JPG 和 PNG 格式的图像")
    
    try:
        # 读取图像文件
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="上传的文件为空")
        
        try:
            image = Image.open(io.BytesIO(contents)).convert('RGB')
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"无法解析图像文件: {str(e)}")
        
        # 图像预处理
        image_tensor = torch.unsqueeze(transformer(image), dim=0)
        image_tensor = image_tensor.to(DEVICE)
        
        # 模型推理
        with torch.no_grad():
            predictions = get_model()(image_tensor)
            softmax = nn.Softmax(dim=1)
            predictions_softmax = softmax(predictions)
            predictions_softmax = torch.squeeze(predictions_softmax)
            predictions_softmax = predictions_softmax.cpu().detach().numpy()
        
        # 获取结果
        max_index = int(predictions_softmax.argmax())
        probability = float(predictions_softmax[max_index])
        predicted_class = CLASSES[max_index]
        
        # 构建响应
        result = {
            "filename": file.filename,
            "predicted_class": predicted_class,
            "probability": round(probability, 4),
            "class_probabilities": {
                CLASSES[i]: round(float(predictions_softmax[i]), 4)
                for i in range(len(CLASSES))
            },
            "model_note": get_load_error() if get_load_error() else "使用训练好的模型"
        }
        
        return JSONResponse(content=result)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理图像时出错: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
