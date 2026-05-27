import os
import random
import numpy as np
from tqdm import tqdm
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.models import densenet121, DenseNet121_Weights
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

DATASET_PATH = r"Enter Your Dataset Path"

PREPROCESSED_OUTPUT_PATH = r"Enter Your Output Preprocessed Path"

EPOCHS = 1
BATCH_SIZE = 10
LEARNING_RATE = 0.0003
DROPOUT = 0.5
IMAGE_SIZE = 208


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_preprocessed_images(data_dir, output_dir):

    os.makedirs(output_dir, exist_ok=True)

    preprocess_tfms = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    for root, _, files in os.walk(data_dir):

        for file in files:

            if file.lower().endswith((
                ".png",
                ".jpg",
                ".jpeg",
                ".bmp",
                ".tif",
                ".tiff"
            )):

                img_path = os.path.join(root, file)

                rel_path = os.path.relpath(
                    img_path,
                    data_dir
                )

                save_path = os.path.join(
                    output_dir,
                    rel_path
                )

                os.makedirs(
                    os.path.dirname(save_path),
                    exist_ok=True
                )

                image = Image.open(img_path).convert("RGB")

                tensor = preprocess_tfms(image)

                
                tensor = tensor * std + mean

                tensor = torch.clamp(tensor, 0, 1)

                img = transforms.ToPILImage()(tensor)

                img.save(save_path)

    print(f"\nPreprocessed images saved in : {output_dir}")


def get_loaders(data_dir):

    train_tfms = transforms.Compose([

        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.7, 1.0)
        ),

        transforms.RandomHorizontalFlip(),

        transforms.RandomVerticalFlip(),

        transforms.RandomRotation(30),

        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3
        ),

        transforms.GaussianBlur(kernel_size=3),

        transforms.ToTensor(),

        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    eval_tfms = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    full_dataset = datasets.ImageFolder(
        data_dir,
        transform=train_tfms
    )

    train_size = int(0.7 * len(full_dataset))
    val_size = int(0.15 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size

    train_set, val_set, test_set = random_split(
        full_dataset,
        [train_size, val_size, test_size]
    )

    val_set.dataset.transform = eval_tfms
    test_set.dataset.transform = eval_tfms

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )

    test_loader = DataLoader(
        test_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        full_dataset.classes
    )


def accuracy_score_torch(logits, labels):

    preds = torch.argmax(logits, dim=1)

    return (preds == labels).float().mean().item()


class ScaleAttention(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        branch_channels = out_channels // 4

        self.conv1 = nn.Conv2d(
            in_channels,
            branch_channels,
            kernel_size=1
        )

        self.conv3 = nn.Conv2d(
            in_channels,
            branch_channels,
            kernel_size=3,
            padding=1
        )

        self.conv5 = nn.Conv2d(
            in_channels,
            branch_channels,
            kernel_size=5,
            padding=2
        )

        self.conv7 = nn.Conv2d(
            in_channels,
            branch_channels,
            kernel_size=7,
            padding=3
        )

        self.attention = nn.Sequential(

            nn.AdaptiveAvgPool2d(1),

            nn.Conv2d(
                out_channels,
                max(out_channels // 8, 8),
                kernel_size=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                max(out_channels // 8, 8),
                out_channels,
                kernel_size=1
            ),

            nn.Sigmoid()
        )

        self.bn = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        x = torch.cat([

            self.conv1(x),
            self.conv3(x),
            self.conv5(x),
            self.conv7(x)

        ], dim=1)

        weight = self.attention(x)

        x = x * weight

        return self.relu(self.bn(x))


class AxisAttention(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.query = nn.Conv2d(
            channels,
            channels // 8,
            kernel_size=1
        )

        self.key = nn.Conv2d(
            channels,
            channels // 8,
            kernel_size=1
        )

        self.value = nn.Conv2d(
            channels,
            channels,
            kernel_size=1
        )

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):

        b, c, h, w = x.size()

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        
        q_h = q.mean(dim=2).permute(0, 2, 1)

        k_h = k.mean(dim=2)

        attn_h = torch.softmax(
            torch.bmm(q_h, k_h),
            dim=-1
        )

        v_h = v.mean(dim=2).permute(0, 2, 1)

        out_h = torch.bmm(attn_h, v_h)

        out_h = out_h.permute(0, 2, 1)

        out_h = out_h.unsqueeze(2).expand(-1, -1, h, -1)

        
        q_v = q.mean(dim=3).permute(0, 2, 1)

        k_v = k.mean(dim=3)

        attn_v = torch.softmax(
            torch.bmm(q_v, k_v),
            dim=-1
        )

        v_v = v.mean(dim=3).permute(0, 2, 1)

        out_v = torch.bmm(attn_v, v_v)

        out_v = out_v.permute(0, 2, 1)

        out_v = out_v.unsqueeze(3).expand(-1, -1, -1, w)

        return x + self.gamma * (out_h + out_v)


class CustomizedNet121(nn.Module):

    def __init__(
        self,
        num_classes,
        dropout=0.5,
        pretrained=True
    ):

        super().__init__()

        weights = (
            DenseNet121_Weights.DEFAULT
            if pretrained else None
        )

        base = densenet121(weights=weights)

        self.initial = nn.Sequential(

            base.features.conv0,
            base.features.norm0,
            base.features.relu0,
            base.features.pool0,
        )

        self.scale_attention = ScaleAttention(64, 64)

        self.axis_attention = AxisAttention(64)

        self.features = nn.Sequential(

            base.features.denseblock1,
            base.features.transition1,

            base.features.denseblock2,
            base.features.transition2,

            base.features.denseblock3,
            base.features.transition3,

            base.features.denseblock4,
            base.features.norm5,
        )

        self.classifier = nn.Sequential(

            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),

            nn.Dropout(0.5),

            nn.Linear(1024, num_classes)
        )

    def forward(self, x):

        x = self.initial(x)

        x = self.scale_attention(x)

        x = self.axis_attention(x)

        x = self.features(x)

        x = F.relu(x, inplace=True)

        return self.classifier(x)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0
    total_acc = 0

    for images, labels in tqdm(loader, desc="Training"):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        total_acc += accuracy_score_torch(
            outputs,
            labels
        )

    return (
        total_loss / len(loader),
        total_acc / len(loader)
    )


def validate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0
    total_acc = 0

    with torch.no_grad():

        for images, labels in tqdm(
            loader,
            desc="Validation"
        ):

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            total_acc += accuracy_score_torch(
                outputs,
                labels
            )

    return (
        total_loss / len(loader),
        total_acc / len(loader)
    )


def specificity_score(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    specificities = []

    for i in range(len(cm)):

        tn = cm.sum() - (
            cm[i, :].sum() +
            cm[:, i].sum() -
            cm[i, i]
        )

        fp = cm[:, i].sum() - cm[i, i]

        specificities.append(
            tn / (tn + fp + 1e-8)
        )

    return float(np.mean(specificities))


def main():

    set_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\nUsing Device :", device)

    
    save_preprocessed_images(
        DATASET_PATH,
        PREPROCESSED_OUTPUT_PATH
    )

    train_loader, val_loader, test_loader, classes = get_loaders(
        DATASET_PATH
    )

    model = CustomizedNet121(
        num_classes=len(classes),
        dropout=DROPOUT,
        pretrained=True
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-3
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=3
    )

    best_acc = 0.0

    os.makedirs("outputs", exist_ok=True)

    for epoch in range(EPOCHS):

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_acc = validate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_acc)

        print(f"\nEpoch [{epoch+1}/{EPOCHS}]")

        print(f"Train Loss : {train_loss:.4f}")
        print(f"Train Acc  : {train_acc:.4f}")

        print(f"Val Loss   : {val_loss:.4f}")
        print(f"Val Acc    : {val_acc:.4f}")

        if val_acc > best_acc and val_acc < 0.99:

            best_acc = val_acc

            torch.save({

                "model_state": model.state_dict(),
                "classes": classes

            }, "outputs/best_model.pth")

            print("Best model saved!")

    print("\n==============================")
    print("FINAL EVALUATION")
    print("==============================")

    ckpt = torch.load(
        "outputs/best_model.pth",
        map_location=device
    )

    model.load_state_dict(
        ckpt["model_state"]
    )

    model.eval()

    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            probs = F.softmax(
                outputs,
                dim=1
            ).cpu().numpy()

            preds = np.argmax(probs, axis=1)

            all_probs.extend(probs)

            all_preds.extend(preds)

            all_labels.extend(labels.numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    acc = accuracy_score(y_true, y_pred)

    prec = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    rec = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    spec = specificity_score(
        y_true,
        y_pred
    )

    misdetection = 1 - acc

    try:

        auc = roc_auc_score(
            y_true,
            y_prob,
            multi_class="ovr"
        )

    except Exception:

        auc = 0.0

    print(f"\nAccuracy          : {acc * 100:.2f}%")

    print(f"Precision         : {prec * 100:.2f}%")

    print(f"Recall            : {rec * 100:.2f}%")

    print(f"F1-score          : {f1 * 100:.2f}%")

    print(f"Specificity       : {spec * 100:.2f}%")

    print(f"Misdetection Rate : {misdetection * 100:.2f}%")

    print(f"AUC-ROC           : {auc:.4f}")

    print("\nClassification Report\n")

    print(classification_report(
        y_true,
        y_pred,
        target_names=classes,
        zero_division=0
    ))


if __name__ == "__main__":

    main()

