import os
import gdown
from tqdm import tqdm
from config import objectsDir

# I have select and uploaded objects to my drive and here I download them
files = [
    ("1hFOFRbh9WryNef3l8onDzHt5osVGy9fG", "mario.png"),
    ("1uI_L8xFM3RXsZiBjdLKo5s3rf9p9ZTmT", "luigi.png"),
    ("1p2uxUJ8CY4wLB9GItteaFegLAQlxtVnB", "peach.png"),
]

for fileID, filename in tqdm(files, desc="Downloading Objects"):
    url = f"https://drive.google.com/uc?id={fileID}"
    output = os.path.join(objectsDir, filename)
    gdown.download(url, output, quiet=True)
print()