import os
import torch
import runpy
import random
from predict import predict
from model import DetectionNet
from config import device, modelsDir, testImages, testAnnotations

# Step 1: Download object images
print("STEP 1: Downloading Object Images")
runpy.run_path('downloadobjs.py')

# Step 2: Download background images
print("STEP 2: Downloading Background Images")
runpy.run_path('downloadbgs.py')

# Step 3: Generate dataset
print("STEP 3: Generating Dataset")
runpy.run_path('generatedataset.py')

# Step 4: Split dataset into train/test/val
print("STEP 4: Splitting Dataset")
runpy.run_path('splitdata.py')

# Step 5: Train model (this will save the best model automatically)
print("STEP 5: Training Model")
runpy.run_path('train.py')

# Step 6: Load the best model
print("STEP 6: Loading Best Model")
model = DetectionNet(num_classes=3).to(device)
checkpoint = torch.load(os.path.join(modelsDir, 'bestmodel.pth'), map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print("Best model loaded successfully!\n")

# Step 7: Make prediction on a random test image
print("STEP 7: Making Prediction\n")
path = random.choice(os.listdir(testImages))
predict(os.path.join(testImages, path), model, device, annotation_folder=testAnnotations)