import os
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, image_folder, annotation_folder, transform=None, augment=False, increase=2):
        self.image_folder = image_folder
        self.annotation_folder = annotation_folder
        self.imageFiles = [f for f in os.listdir(image_folder)]
        self.transform = transforms.Compose([transforms.ToTensor()])
        self.augment = augment
        if self.augment:
            self.imageFiles = self.imageFiles * increase

    def __len__(self):
        return len(self.imageFiles)

    def __getitem__(self, idx):
        img_name = self.imageFiles[idx % (len(self.imageFiles) // (2 if self.augment else 1))]
        img_path = os.path.join(self.image_folder, img_name)
        image = Image.open(img_path).convert("RGB")

        if self.augment and idx >= len(self.imageFiles) // 2:
            aug_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(20),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor()
            ])
            image = aug_transform(image)
        else:
            if self.transform:
                image = self.transform(image)

        annot_path = os.path.join(self.annotation_folder, os.path.splitext(img_name)[0] + '.txt')
        boxes = []
        if os.path.exists(annot_path):
            with open(annot_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls, x, y, w, h = map(float, parts)
                        boxes.append([cls, x, y, w, h])

        # return image and its annotation
        return image, torch.tensor(boxes, dtype=torch.float32)