import os
import torch
import numpy as np
from PIL import Image
from config import device
from model import DetectionNet
from torchvision import transforms

def predict(image_path, model, device, annotation_folder=None):
    image = Image.open(image_path).convert("RGB")
    img_width, img_height = image.size

    transform = transforms.Compose([transforms.ToTensor()])
    image_tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        bbox_pred, cls_pred = model(image_tensor)

    bbox_pred = bbox_pred.cpu().numpy()[0]
    cls_pred = cls_pred.cpu().numpy()[0]
    predicted_class = np.argmax(cls_pred)

    pred_x_center = bbox_pred[0] * img_width
    pred_y_center = bbox_pred[1] * img_height
    pred_width = bbox_pred[2] * img_width
    pred_height = bbox_pred[3] * img_height
    pred_x1 = pred_x_center - pred_width / 2
    pred_y1 = pred_y_center - pred_height / 2

    gt_boxes = []
    if annotation_folder:
        img_name = os.path.basename(image_path)
        annot_path = os.path.join(annotation_folder, os.path.splitext(img_name)[0] + '.txt')
        if os.path.exists(annot_path):
            with open(annot_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls, x, y, w, h = map(float, parts)
                        gt_boxes.append([cls, x, y, w, h])

    print(f"\nPrediction Details:")
    print(f"Predicted Class: {predicted_class}")
    print(f"Class Confidence: {cls_pred}")
    print(f"Bounding Box (normalized): x={bbox_pred[0]:.3f}, y={bbox_pred[1]:.3f}, w={bbox_pred[2]:.3f}, h={bbox_pred[3]:.3f}")
    print(f"Bounding Box (pixels): x={pred_x1:.1f}, y={pred_y1:.1f}, w={pred_width:.1f}, h={pred_height:.1f}")

