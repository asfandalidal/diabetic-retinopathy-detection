# Diabetic Retinopathy Detection System

An AI-powered medical imaging solution for automated detection and classification of Diabetic Retinopathy using deep learning.

## Overview

Diabetic Retinopathy (DR) is a serious complication of diabetes that affects the retina and can lead to permanent vision loss if not detected early. This project implements a custom Convolutional Neural Network (CNN) to automatically classify retinal images into five severity levels, enabling early detection and intervention.

## Features

- **Custom CNN Architecture**: Built from scratch using PyTorch (no pretrained weights)
- **Multi-class Classification**: Classifies images into 5 DR severity levels
- **Model Explainability**: Integrated Grad-CAM and SHAP for transparent predictions
- **Real-time Inference**: Average 0.0058 seconds per image
- **User-friendly Deployment**: Streamlit web interface for easy interaction

## Classification Categories

1. **No DR** (Healthy)
2. **Mild DR**
3. **Moderate DR**
4. **Severe DR**
5. **Proliferative DR**

## Dataset

- **Source**: Kaggle - Balanced Diabetic Retinopathy Dataset
- **Format**: JPEG/PNG images
- **Preprocessing**:
  - Image resizing to fixed dimensions
  - Normalization
  - Data augmentation (rotations, flips, contrast adjustments)

## Model Architecture

```
Custom CNN (PyTorch)
├── 4 Convolutional Blocks
│   ├── Conv2D
│   ├── BatchNorm
│   ├── ReLU
│   └── MaxPooling
└── Fully Connected Layers
    ├── Dense (512 units)
    └── Output Layer (5 classes)
```

## Performance Metrics

| Metric | Score |
|--------|-------|
| **Overall Accuracy** | 61% |
| **Macro F1-Score** | 0.61 |

### Class-wise Performance

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| No DR | 0.57 | 0.56 | 0.57 |
| Mild DR | 0.51 | 0.58 | 0.54 |
| Moderate DR | 0.49 | 0.37 | 0.42 |
| **Severe DR** | **0.70** | **0.73** | **0.72** |
| **Proliferative DR** | **0.75** | **0.82** | **0.78** |

The model performs exceptionally well on clinically significant cases (Severe and Proliferative DR), which is crucial for medical screening applications.

## Explainability

### Grad-CAM (Gradient-weighted Class Activation Mapping)
- Visualizes regions that influence model decisions
- Confirms focus on retinal lesions, hemorrhages, and abnormal blood vessels
- Builds trust in medical AI predictions

### SHAP (SHapley Additive exPlanations)
- Quantifies contribution of image regions
- Provides feature-level explanations
- Enhances model interpretability

## Installation

```bash
# Clone the repository
git clone https://github.com/asfandalidal/diabetic-retinopathy-detection.git
cd diabetic-retinopathy-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training the Model

```bash
python train.py --data_path /path/to/dataset --epochs 50 --batch_size 32
```

### Running the Streamlit App

```bash
streamlit run app.py
```

Then open your browser and navigate to `http://localhost:8501`

### Making Predictions

```python
from model import DRClassifier
from utils import preprocess_image

# Load model
model = DRClassifier()
model.load_state_dict(torch.load('best_model.pth'))

# Predict
image = preprocess_image('path/to/retinal_image.jpg')
prediction = model.predict(image)
print(f"Predicted Class: {prediction}")
```

## Technical Stack

- **Framework**: PyTorch
- **Deployment**: Streamlit
- **Explainability**: Grad-CAM, SHAP
- **Hardware**: Kaggle GPU (Training)
- **Loss Function**: CrossEntropyLoss
- **Optimizer**: Adam

## Performance

- **Inference Speed**: 0.0058 seconds per image
- **Real-time Capable**: Suitable for clinical screening applications
- **Hardware Requirements**: CPU sufficient for inference

## Hackathon Project

**Team**: Solo Vision  
**Developer**: Asfand Ali  
**Project Type**: Medical Image Classification


- Kaggle for providing the Balanced Diabetic Retinopathy Dataset
- PyTorch community for excellent documentation
- Medical professionals for domain expertise
