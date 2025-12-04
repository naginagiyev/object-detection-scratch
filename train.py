import os
import torch
import torch.nn as nn
from tqdm import tqdm
from model import DetectionNet
from dataset import CustomDataset
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from config import device, modelsDir, trainImages, trainAnnotations
from config import testImages, testAnnotations, valImages, valAnnotations

# create datasets
trainDataset = CustomDataset(trainImages, trainAnnotations, augment=True, increase=2)
testDataset = CustomDataset(testImages, testAnnotations, augment=True, increase=2)
valDataset = CustomDataset(valImages, valAnnotations, augment=True, increase=2)

# create dataloaders
trainLoader = DataLoader(trainDataset, batch_size=8, shuffle=True, pin_memory=True, num_workers=2, collate_fn=lambda x: tuple(zip(*x)))
valLoader = DataLoader(valDataset, batch_size=8, shuffle=False, pin_memory=True, num_workers=2, collate_fn=lambda x: tuple(zip(*x)))
testLoader = DataLoader(testDataset, batch_size=8, shuffle=False, pin_memory=True, num_workers=2, collate_fn=lambda x: tuple(zip(*x)))

model = DetectionNet(num_classes=3).to(device)
bbox_criterion = nn.SmoothL1Loss()
cls_criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)
scaler = GradScaler()

epochs = 25
bestLoss = float('inf')
patience_counter = 0
patience_limit = 3
bbox_weight = 5.0
cls_weight = 1.0

trainLosses, valLosses = [], []
train_bbox, val_bbox = [], []
train_cls, val_cls = [], []

for epoch in range(epochs):
    model.train()
    runningLoss = 0.0
    runningBboxLoss = 0.0
    runningClsLoss = 0.0

    for images, targets in tqdm(trainLoader, desc=f"Epoch {epoch+1}/{epochs}"):
        images = torch.stack([img.to(device, non_blocking=True) for img in images])
        targets = [t.to(device, non_blocking=True) for t in targets]

        optimizer.zero_grad(set_to_none=True)

        with autocast():
            bboxes_pred, cls_pred = model(images)

            batch_loss = 0.0
            batch_bbox_loss = 0.0
            batch_cls_loss = 0.0
            valid_samples = 0

            for i, t in enumerate(targets):
                if len(t) == 0:
                    continue

                cls_true = t[0, 0].long()
                bbox_true = t[0, 1:5]

                bbox_loss = bbox_criterion(bboxes_pred[i], bbox_true)
                cls_loss = cls_criterion(cls_pred[i].unsqueeze(0), cls_true.unsqueeze(0))

                batch_bbox_loss += bbox_loss
                batch_cls_loss += cls_loss
                batch_loss += bbox_weight * bbox_loss + cls_weight * cls_loss
                valid_samples += 1

            if valid_samples > 0:
                batch_loss = batch_loss / valid_samples
                batch_bbox_loss = batch_bbox_loss / valid_samples
                batch_cls_loss = batch_cls_loss / valid_samples

        if valid_samples == 0:
            continue

        scaler.scale(batch_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        runningLoss += batch_loss.item()
        runningBboxLoss += batch_bbox_loss.item()
        runningClsLoss += batch_cls_loss.item()

    trainLoss = runningLoss / len(trainLoader)
    trainBboxLoss = runningBboxLoss / len(trainLoader)
    trainClsLoss = runningClsLoss / len(trainLoader)
    trainLosses.append(trainLoss)
    train_bbox.append(trainBboxLoss)
    train_cls.append(trainClsLoss)

    model.eval()
    valLoss = 0.0
    valBboxLoss = 0.0
    valClsLoss = 0.0

    with torch.no_grad(), autocast():
        for images, targets in valLoader:
            images = torch.stack([img.to(device, non_blocking=True) for img in images])
            targets = [t.to(device, non_blocking=True) for t in targets]

            bboxes_pred, cls_pred = model(images)

            batch_loss = 0.0
            batch_bbox_loss = 0.0
            batch_cls_loss = 0.0
            valid_samples = 0

            for i, t in enumerate(targets):
                if len(t) == 0:
                    continue

                cls_true = t[0, 0].long()
                bbox_true = t[0, 1:5]

                bbox_loss = bbox_criterion(bboxes_pred[i], bbox_true)
                cls_loss = cls_criterion(cls_pred[i].unsqueeze(0), cls_true.unsqueeze(0))

                batch_bbox_loss += bbox_loss
                batch_cls_loss += cls_loss
                batch_loss += bbox_weight * bbox_loss + cls_weight * cls_loss
                valid_samples += 1

            if valid_samples > 0:
                valLoss += batch_loss.item() / valid_samples
                valBboxLoss += batch_bbox_loss.item() / valid_samples
                valClsLoss += batch_cls_loss.item() / valid_samples

    valLoss /= len(valLoader)
    valBboxLoss /= len(valLoader)
    valClsLoss /= len(valLoader)
    valLosses.append(valLoss)
    val_bbox.append(valBboxLoss)
    val_cls.append(valClsLoss)

    current_lr = optimizer.param_groups[0]['lr']
    print(f"Epoch {epoch+1}/{epochs} | LR: {current_lr:.2e}")
    print(f"Train - Total: {trainLoss:.4f} | Bbox: {trainBboxLoss:.4f} | Cls: {trainClsLoss:.4f}")
    print(f"Val   - Total: {valLoss:.4f} | Bbox: {valBboxLoss:.4f} | Cls: {valClsLoss:.4f}")

    scheduler.step()

    if valLoss < bestLoss:
        improvement = (bestLoss - valLoss) / bestLoss if bestLoss != float('inf') else 1.0
        print(f"✓ Validation loss improved by {improvement*100:.2f}%! Saving model...")
        bestLoss = valLoss
        patience_counter = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_loss': bestLoss,
        }, os.path.join(modelsDir, 'bestmodel.pth'))
    else:
        patience_counter += 1
        print(f"No improvement. Patience: {patience_counter}/{patience_limit}")

        if patience_counter >= patience_limit:
            print(f"Early stopping after {patience_limit} epochs without improvement.")
            break

print("\n" + "="*50)
print("FINAL EVALUATION ON TEST SET")
print("="*50)

checkpoint = torch.load(os.path.join(modelsDir, 'bestmodel.pth'))
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

testLoss = 0.0
testBboxLoss = 0.0
testClsLoss = 0.0

with torch.no_grad(), autocast():
    for images, targets in testLoader:
        images = torch.stack([img.to(device, non_blocking=True) for img in images])
        targets = [t.to(device, non_blocking=True) for t in targets]

        bboxes_pred, cls_pred = model(images)

        batch_loss = 0.0
        batch_bbox_loss = 0.0
        batch_cls_loss = 0.0
        valid_samples = 0

        for i, t in enumerate(targets):
            if len(t) == 0:
                continue

            cls_true = t[0, 0].long()
            bbox_true = t[0, 1:5]

            bbox_loss = bbox_criterion(bboxes_pred[i], bbox_true)
            cls_loss = cls_criterion(cls_pred[i].unsqueeze(0), cls_true.unsqueeze(0))

            batch_bbox_loss += bbox_loss
            batch_cls_loss += cls_loss
            batch_loss += bbox_weight * bbox_loss + cls_weight * cls_loss
            valid_samples += 1

        if valid_samples > 0:
            testLoss += batch_loss.item() / valid_samples
            testBboxLoss += batch_bbox_loss.item() / valid_samples
            testClsLoss += batch_cls_loss.item() / valid_samples

testLoss /= len(testLoader)
testBboxLoss /= len(testLoader)
testClsLoss /= len(testLoader)

print(f"\nFinal Results:")
print(f"Train Loss: {trainLosses[-1]:.4f}")
print(f"Best Val Loss: {bestLoss:.4f}")
print(f"Test Loss: {testLoss:.4f}")
print(f"  - Bbox Loss: {testBboxLoss:.4f}")
print(f"  - Cls Loss: {testClsLoss:.4f}")

torch.cuda.empty_cache()