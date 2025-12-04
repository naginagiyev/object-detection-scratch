import os
import shutil
from tqdm import tqdm
from config import imagesDir, annotationsDir, trainImages, testImages
from config import valImages, trainAnnotations, testAnnotations, valAnnotations

# this code split dataset into train/test/val and move them to their folders
# set train/test/val datasets' sizes
trainSize, testSize, valSize = 0.80, 0.05, 0.15
# list all images
images = sorted(os.listdir(imagesDir), key=lambda x: int(x.split(".")[0]))

train_end = int(len(images) * trainSize)
val_end = int(len(images) * (trainSize + valSize))

trainImgs = images[:train_end]
valImgs = images[train_end:val_end]
testImgs = images[val_end:]

# move files
for img in tqdm(trainImgs, desc="Moving train images"):
    os.rename(os.path.join(imagesDir, img), os.path.join(trainImages, img))
    os.rename(os.path.join(annotationsDir, img.replace(".png", ".txt")), os.path.join(trainAnnotations, img.replace(".png", ".txt")))

for img in tqdm(testImgs, desc="Moving test images"):
    os.rename(os.path.join(imagesDir, img), os.path.join(testImages, img))
    os.rename(os.path.join(annotationsDir, img.replace(".png", ".txt")), os.path.join(testAnnotations, img.replace(".png", ".txt")))

for img in tqdm(valImgs, desc="Moving val images"):
    os.rename(os.path.join(imagesDir, img), os.path.join(valImages, img))
    os.rename(os.path.join(annotationsDir, img.replace(".png", ".txt")), os.path.join(valAnnotations, img.replace(".png", ".txt")))

shutil.rmtree(imagesDir)
shutil.rmtree(annotationsDir)
print()