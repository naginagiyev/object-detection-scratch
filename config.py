import os
import torch

# train either using gpu or cpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# define folders' paths
projectDir = os.getcwd()
dataDir = os.path.join(projectDir, 'data')
objectsDir = os.path.join(dataDir, 'objects')
backgroundsDir = os.path.join(dataDir, 'backgrounds')
imagesDir = os.path.join(dataDir, 'images')
annotationsDir = os.path.join(dataDir, 'annotations')
modelsDir = os.path.join(projectDir, 'models')

trainImages = os.path.join(dataDir, 'trainImages')
testImages = os.path.join(dataDir, 'testImages')
valImages = os.path.join(dataDir, 'valImages')
trainAnnotations = os.path.join(dataDir, 'trainAnnotations')
testAnnotations = os.path.join(dataDir, 'testAnnotations')
valAnnotations = os.path.join(dataDir, 'valAnnotations')

# create folders
os.makedirs(dataDir, exist_ok=True)
os.makedirs(objectsDir, exist_ok=True)
os.makedirs(backgroundsDir, exist_ok=True)
os.makedirs(imagesDir, exist_ok=True)
os.makedirs(annotationsDir, exist_ok=True)
os.makedirs(modelsDir, exist_ok=True)

os.makedirs(trainImages, exist_ok=True)
os.makedirs(testImages, exist_ok=True)
os.makedirs(valImages, exist_ok=True)
os.makedirs(trainAnnotations, exist_ok=True)
os.makedirs(testAnnotations, exist_ok=True)
os.makedirs(valAnnotations, exist_ok=True)