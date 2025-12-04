# Object Detection from Scratch

A deep learning project for object detection that detects and localizes Mario, Luigi, and Peach characters in images. The project includes a complete pipeline from dataset generation to model training and prediction.

## Overview

This project implements a custom convolutional neural network for object detection that can:
- **Classify** objects into 3 classes: Mario (0), Luigi (1), and Peach (2)
- **Localize** objects by predicting bounding boxes (x_center, y_center, width, height)

The model uses a ResNet-inspired architecture with Spatial Pyramid Pooling (SPP) and dual heads for bounding box regression and classification.

## Project Structure

```
.
├── main.py                 # Main pipeline script (runs all steps)
├── model.py                # DetectionNet model architecture
├── train.py                # Training script with validation and early stopping
├── predict.py              # Prediction script for inference
├── config.py               # Configuration and path definitions
├── dataset.py              # Custom PyTorch Dataset class
├── downloadobjs.py         # Downloads object images (Mario, Luigi, Peach)
├── downloadbgs.py          # Downloads background images from Google
├── generatedataset.py      # Generates synthetic dataset
├── splitdata.py            # Splits dataset into train/val/test
├── data/                   # Data directory
│   ├── objects/            # Object images (Mario, Luigi, Peach)
│   ├── backgrounds/        # Background images
│   ├── trainImages/        # Training images
│   ├── trainAnnotations/   # Training annotations (YOLO format)
│   ├── valImages/          # Validation images
│   ├── valAnnotations/     # Validation annotations
│   ├── testImages/         # Test images
│   └── testAnnotations/    # Test annotations
└── models/                 # Saved model checkpoints
    └── bestmodel.pth       # Best model checkpoint
```

## Features

- **Synthetic Dataset Generation**: Automatically creates a dataset by compositing objects onto diverse backgrounds
- **Data Augmentation**: Random horizontal flips, rotations, and color jitter during training
- **Custom Architecture**: ResNet-style residual blocks with Spatial Pyramid Pooling
- **Dual-Task Learning**: Simultaneous bounding box regression and classification
- **Early Stopping**: Prevents overfitting with patience-based early stopping
- **Mixed Precision Training**: Uses FP16 for faster training with GradScaler
- **Comprehensive Evaluation**: Separate evaluation on train, validation, and test sets

## Model Architecture

The `DetectionNet` model consists of:

1. **Initial Convolution Block**: 7x7 conv + BatchNorm + ReLU + MaxPool
2. **Residual Blocks**: 4 layers with increasing channels (128 → 256 → 512)
3. **Spatial Pyramid Pooling (SPP)**: Multi-scale feature pooling
4. **Refinement Layers**: Additional convolutions for feature refinement
5. **Dual Heads**:
   - **Bounding Box Head**: Predicts normalized coordinates (x_center, y_center, width, height)
   - **Classification Head**: Predicts class probabilities for 3 classes

## Usage

### Quick Start

Run the complete pipeline (downloads data, generates dataset, trains model, and makes predictions):

```bash
python main.py
```

### Step-by-Step Execution

If you prefer to run steps individually:

1. **Download Object Images**:
   ```bash
   python downloadobjs.py
   ```

2. **Download Background Images**:
   ```bash
   python downloadbgs.py
   ```
   Note: This downloads images from Google Images using icrawler. It may take some time.

3. **Generate Dataset**:
   ```bash
   python generatedataset.py
   ```
   This creates synthetic images by placing objects on backgrounds with random scaling, rotation, and positioning.

4. **Split Dataset**:
   ```bash
   python splitdata.py
   ```
   Splits the dataset into train (80%), validation (15%), and test (5%) sets.

5. **Train Model**:
   ```bash
   python train.py
   ```
   Trains the model with:
   - 25 epochs (with early stopping)
   - Batch size: 8
   - Learning rate: 2e-4 (with cosine annealing)
   - Mixed precision training
   - Automatic best model saving

6. **Make Predictions**:
   ```python
   from predict import predict
   from model import DetectionNet
   import torch
   from config import device, modelsDir, testImages, testAnnotations
   
   # Load model
   model = DetectionNet(num_classes=3).to(device)
   checkpoint = torch.load(os.path.join(modelsDir, 'bestmodel.pth'), map_location=device)
   model.load_state_dict(checkpoint['model_state_dict'])
   model.eval()
   
   # Predict on an image
   image_path = "path/to/image.png"
   predict(image_path, model, device, annotation_folder=testAnnotations)
   ```

## Configuration

Edit `config.py` to modify:
- Device selection (CPU/GPU)
- Directory paths
- Dataset split ratios (in `splitdata.py`)

## Training Parameters

The training script (`train.py`) uses the following hyperparameters:

- **Epochs**: 25 (with early stopping)
- **Batch Size**: 8
- **Learning Rate**: 2e-4
- **Optimizer**: AdamW with weight decay 1e-4
- **Scheduler**: CosineAnnealingLR
- **Loss Weights**: Bbox loss weight = 5.0, Classification loss weight = 1.0
- **Early Stopping**: Patience = 3 epochs
- **Gradient Clipping**: Max norm = 1.0
- **Data Augmentation**: 2x dataset increase with random transforms

## Dataset Format

Annotations are stored in YOLO format:
```
class_id x_center y_center width height
```
All coordinates are normalized (0-1).

Example:
```
0 0.5 0.5 0.2 0.3
```

## Model Output

The model outputs:
- **Bounding Box**: Normalized coordinates `[x_center, y_center, width, height]` (values between 0-1)
- **Classification**: Logits for 3 classes `[Mario, Luigi, Peach]`

## Notes

- The background download script uses Google Images crawler and may take significant time
- All images are resized to 640x360 pixels
- The model automatically uses GPU if available, otherwise falls back to CPU
- Best model checkpoint is automatically saved to `models/bestmodel.pth`