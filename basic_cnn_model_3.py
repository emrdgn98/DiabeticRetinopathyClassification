# PyTorch 5-class Diabetic Retinopathy classification
# Transfer Learning Model (ResNet50) with Class Imbalance Handling

import os
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# =====================
# Config
# =====================
DATA_DIR = "kaggle_retina"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
CSV_PATH = os.path.join(DATA_DIR, "train.csv")

BATCH_SIZE = 16
EPOCHS = 50
LR = 1e-4
NUM_CLASSES = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =====================
# Transfer Learning Model
# =====================
class TransferLearningModel(nn.Module):
    def __init__(self, num_classes=5, pretrained=True):
        super(TransferLearningModel, self).__init__()
        
        # Pre-trained ResNet50 kullan
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Son katmanı değiştir
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

# =====================
# Dataset
# =====================
class RetinaDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.df.loc[idx, "id_code"]
        label = self.df.loc[idx, "diagnosis"]
        img_path = os.path.join(self.img_dir, img_id + ".png")
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)

# =====================
# Transforms
# =====================
train_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Ek augmentation
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# =====================
# Load data
# =====================
df = pd.read_csv(CSV_PATH)

# Sınıf dağılımını göster
print("=" * 50)
print("CLASS DISTRIBUTION:")
print(df['diagnosis'].value_counts().sort_index())
print("=" * 50)

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["diagnosis"],
    random_state=42
)

# =====================
# CLASS IMBALANCE ÇÖZÜMÜ 1: Class Weights
# =====================
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_df['diagnosis']),
    y=train_df['diagnosis']
)
class_weights = torch.FloatTensor(class_weights).to(DEVICE)

print("\nCLASS WEIGHTS:")
for i, weight in enumerate(class_weights):
    print(f"Class {i}: {weight:.4f}")
print("=" * 50)

# =====================
# CLASS IMBALANCE ÇÖZÜMÜ 2: WeightedRandomSampler
# =====================
class_counts = train_df['diagnosis'].value_counts().sort_index()
sample_weights = [1.0 / class_counts[label] for label in train_df['diagnosis']]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# =====================
# DataLoaders
# =====================
train_ds = RetinaDataset(train_df, TRAIN_DIR, train_tfms)
val_ds = RetinaDataset(val_df, TRAIN_DIR, val_tfms)

# Sampler kullanıldığında shuffle=False olmalı
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# =====================
# Model
# =====================
model = TransferLearningModel(num_classes=NUM_CLASSES, pretrained=True)
model.to(DEVICE)
print(f"Using Transfer Learning Model (ResNet50) with Class Balancing")

# Weighted Cross Entropy Loss
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# =====================
# Training
# =====================
best_f1 = 0.0

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            preds = outputs.argmax(1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {train_loss:.3f} | Macro F1: {macro_f1:.4f}")

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        torch.save(model.state_dict(), "best_transfer_balanced_5class.pth")
        print(f"✓ Best model saved (Macro F1 = {best_f1:.4f})")

# =====================
# Final Evaluation
# =====================
print("\n" + "=" * 50)
print("FINAL VALIDATION RESULTS:")
print("=" * 50)
print(f"\nMacro F1 Score: {best_f1:.4f}")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=[f"Class {i}" for i in range(NUM_CLASSES)]))
print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# =====================
# Test prediction + submission
# =====================
class TestDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.imgs = sorted(os.listdir(img_dir))
        self.transform = transform

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_name = self.imgs[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, img_name.replace(".png", "")


test_ds = TestDataset(TEST_DIR, val_tfms)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

model.load_state_dict(torch.load("best_transfer_balanced_5class.pth"))
model.eval()

results = []
with torch.no_grad():
    for imgs, names in test_loader:
        imgs = imgs.to(DEVICE)
        outputs = model(imgs)
        preds = outputs.argmax(1).cpu().numpy()
        for n, p in zip(names, preds):
            results.append([n, int(p)])

sub_df = pd.DataFrame(results, columns=["id_code", "diagnosis"])
sub_df.to_csv("submission_transfer_balanced_5class.csv", index=False)
print("\n✓ submission_transfer_balanced_5class.csv saved")