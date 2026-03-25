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

## Docker Deployment (CPU)

This project supports Docker deployment for both training and inference on CPU.

### Prerequisites

- Docker installed on your system
- Docker Compose (optional, for multi-service deployment)

### Build Docker Image

```bash
docker build -t image-classification:latest .
```

### Run Training in Docker

```bash
docker run --rm \
  -v $(pwd)/seg_train:/app/seg_train:ro \
  -v $(pwd)/seg_test:/app/seg_test:ro \
  -v $(pwd)/image_classification_ConvNet:/app/image_classification_ConvNet \
  image-classification:latest \
  python train.py --device cpu --num_epochs 20 --batch_size 128 --learning_rate 0.001
```

### Run Inference API in Docker

The Docker image's default entrypoint is the FastAPI inference server:

```bash
docker run --rm \
  -p 8000:8000 \
  -v $(pwd)/image_classification_ConvNet:/app/image_classification_ConvNet:ro \
  -e MODEL_PATH=image_classification_ConvNet/checkpoints/checkpoint_18_best.pth \
  image-classification:latest
```

The API will start on port 8000. If the model checkpoint exists, it will be loaded automatically. If not, the API will start in "degraded" mode and return an error when prediction is requested.

### Using Docker Compose

Start both training and API services:

```bash
docker-compose up -d
```

Start only the API service:

```bash
docker-compose up -d api
```

Start only the training service:

```bash
docker-compose up train
```

Stop all services:

```bash
docker-compose down
```

---

## REST API Usage

The FastAPI-based REST API provides image classification inference endpoints.

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/classes` | GET | Get available classes |
| `/predict` | POST | Classify an image |

### Start the API Server

The Docker image defaults to running the API server:

```bash
docker run -p 8000:8000 -v $(pwd)/image_classification_ConvNet:/app/image_classification_ConvNet:ro image-classification:latest
```

Or run locally without Docker:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

### API Documentation

Once the API is running, access the interactive documentation at:

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Prediction Example

Using `curl`:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -F "file=@/path/to/your/image.jpg"
```

Using Python `requests`:

```python
import requests

url = "http://localhost:8000/predict"
file_path = "path/to/your/image.jpg"

with open(file_path, "rb") as f:
    files = {"file": ("image.jpg", f, "image/jpeg")}
    response = requests.post(url, files=files)

print(response.json())
```

Example response:

```json
{
  "predicted_class": "forest",
  "confidence": 0.9523,
  "probabilities": {
    "buildings": 0.0123,
    "forest": 0.9523,
    "glacier": 0.0089,
    "mountain": 0.0156,
    "sea": 0.0054,
    "street": 0.0055
  },
  "filename": "image.jpg"
}
```

### Health Check

```bash
curl http://localhost:8000/health
```

Response:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_path": "image_classification_ConvNet/checkpoints/checkpoint_18_best.pth",
  "device": "cpu"
}
```

### Get Available Classes

```bash
curl http://localhost:8000/classes
```

Response:

```json
{
  "classes": ["buildings", "forest", "glacier", "mountain", "sea", "street"],
  "num_classes": 6
}
```

---

## GitHub Actions CI

This project includes a GitHub Actions workflow that automatically:

1. Builds the Docker image on every push to `main`/`master` branch
2. Runs smoke tests to verify:
   - Python imports work correctly in container
   - Model can be initialized and forward pass works
   - FastAPI app starts and responds to health/classes endpoints
   - Model inference works when checkpoint is available
3. Runs code linting with flake8

The workflow file is located at `.github/workflows/ci.yml`.

---

## Project Structure

```
.
├── Dockerfile                 # Docker image definition (CPU)
├── docker-compose.yml         # Multi-service Docker Compose
├── requirements.txt           # Python dependencies
├── train.py                   # Training script
├── test.py                    # Testing/prediction script
├── ConvNet.py                 # Neural network model definition
├── utils.py                   # Utility functions
├── app.py                     # FastAPI REST API
├── README.md                  # This file
├── seg_train/                 # Training dataset (not included)
├── seg_test/                  # Test dataset (not included)
├── seg_pred/                  # Prediction dataset (not included)
├── image_classification_ConvNet/  # Model checkpoints and logs
│   └── checkpoints/
│       └── checkpoint_18_best.pth
└── .github/
    └── workflows/
        └── ci.yml             # GitHub Actions CI workflow
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `image_classification_ConvNet/checkpoints/checkpoint_18_best.pth` | Path to the model checkpoint file |

---

## Troubleshooting

### Model not found error

If you get a "Model not loaded" error, ensure:
1. You have trained the model first (run `train.py`)
2. The checkpoint file exists in the expected path
3. The volume mount is correct when using Docker

### CUDA not available

This Docker setup is configured for CPU only. If you need GPU support, you would need to:
1. Use a CUDA-enabled base image
2. Install the GPU version of PyTorch
3. Configure Docker with NVIDIA Container Toolkit
