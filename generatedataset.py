import os
import random
from PIL import Image
from tqdm import tqdm
from config import backgroundsDir, objectsDir, imagesDir, annotationsDir

# this code creates dataset using background images that i collected using icrawler 
# and objects that I downloaded before (mario, luigi, peach)
backgroundImages = os.listdir(backgroundsDir)
objectImages = os.listdir(objectsDir)

indexFile = 0
objectMaps = {"mario.png": 0, "luigi.png": 1, "peach.png": 2}

for backgroundImage in tqdm(backgroundImages * 3, desc="Creating Dataset"):
    bgImagePath = os.path.join(backgroundsDir, backgroundImage)
    for objectImage in objectImages:
        objectPath = os.path.join(objectsDir, objectImage)

        # open images
        background = Image.open(bgImagePath).convert("RGBA")
        object = Image.open(objectPath).convert("RGBA")

        # scale the object randomly
        scaleFactor = random.uniform(0.5, 1)
        newSize = (int(object.width * scaleFactor), int(object.height * scaleFactor))
        object = object.resize(newSize, Image.LANCZOS)

        # rotate randomly
        angle = random.uniform(0, 360)
        object = object.rotate(angle, expand=True)

        # random position
        max_x = background.width - object.width
        max_y = background.height - object.height
        x = random.randint(0, max_x)
        y = random.randint(0, max_y)

        # paste
        background.paste(object, (x, y), object)
        background = background.convert("RGB")

        # save image
        imgPath = os.path.join(imagesDir, f"{indexFile}.png")
        background.save(imgPath)

        # label
        class_id = objectMaps.get(objectImage)
        if class_id is None:
            continue

        x_center = (x + object.width / 2) / background.width
        y_center = (y + object.height / 2) / background.height
        w = object.width / background.width
        h = object.height / background.height

        labelPath = os.path.join(annotationsDir, f"{indexFile}.txt")
        with open(labelPath, "w") as f:
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")

        indexFile += 1
print()