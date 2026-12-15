import os
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageOps

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay)

# ============================================================
# Constant Params
# ============================================================
SEED = 42

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
PATIENCE = 8

CSV_PATH = "metadata.csv"
MODEL_DIR = "models"
RESULT_DIR = "results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ============================================================
# Load Data and Data Preprocessing
# ============================================================

df = pd.read_csv(CSV_PATH)

required_columns = {"image_path", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        "metadata.csv must contain image_path and label columns."
    )

# Standardize label formatting.
df["label"] = df["label"].astype(str).str.strip().str.lower()

CLASS_NAMES = [
    "normal",
    "disease_a",
    "disease_b",
    "disease_c"
]

if set(df["label"].unique()) != set(CLASS_NAMES):
    raise ValueError(
        f"Expected labels {CLASS_NAMES}, "
        f"but found {sorted(df['label'].unique())}"
    )

# Resolve image paths relative to the CSV file.
csv_directory = Path(CSV_PATH).resolve().parent

def resolve_path(path):
    path = Path(path)

    if not path.is_absolute():
        path = csv_directory / path

    return str(path.resolve())


df["image_path"] = df["image_path"].apply(resolve_path)

# Check that every image exists.
missing_files = [
    path for path in df["image_path"]
    if not os.path.isfile(path)
]

if missing_files:
    raise FileNotFoundError(
        f"{len(missing_files)} image files were not found. "
        f"Example: {missing_files[0]}"
    )

print("\nDataset distribution:")
print(df["label"].value_counts().reindex(CLASS_NAMES))

print("\nTotal images:", len(df))


# ============================================================
# 3. STRATIFIED TRAIN / VALIDATION / TEST SPLIT
# ============================================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=SEED
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=SEED
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("\nSplit sizes:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

for name, split in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    print(f"\n{name} distribution:")
    print(split["label"].value_counts().reindex(CLASS_NAMES))


# ============================================================
# 4. IMAGE PREPROCESSING
# ============================================================

class SquarePad:
    """
    Pad an image to a square without stretching its anatomy.
    Padding is added equally on opposite sides where possible.
    """

    def __call__(self, image):

        width, height = image.size

        max_dimension = max(width, height)

        horizontal_padding = max_dimension - width
        vertical_padding = max_dimension - height

        left = horizontal_padding // 2
        right = horizontal_padding - left

        top = vertical_padding // 2
        bottom = vertical_padding - top

        return ImageOps.expand(
            image,
            border=(left, top, right, bottom),
            fill=0
        )


train_transform = transforms.Compose([
    SquarePad(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    # Mild augmentation only.
    transforms.RandomAffine(
        degrees=3,
        translate=(0.02, 0.02)
    ),

    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


eval_transform = transforms.Compose([
    SquarePad(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# ============================================================
# 5. PYTORCH DATASET CLASS
# ============================================================

class ChestCTDataset(Dataset):

    def __init__(self, dataframe, label_map, transform=None):

        self.dataframe = dataframe.reset_index(drop=True)
        self.label_map = label_map
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = row["image_path"]
        label = row["label"]

        image = Image.open(image_path).convert("L")

        if self.transform is not None:
            image = self.transform(image)

        target = self.label_map[label]

        return image, target


def create_loaders(
    train_data,
    val_data,
    test_data,
    label_map
):

    train_dataset = ChestCTDataset(
        train_data,
        label_map,
        train_transform
    )

    val_dataset = ChestCTDataset(
        val_data,
        label_map,
        eval_transform
    )

    test_dataset = ChestCTDataset(
        test_data,
        label_map,
        eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader


# ============================================================
# 6. CUSTOM CNN ARCHITECTURE
# ============================================================

class ChestCNN(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x


# ============================================================
# 7. CLASS WEIGHTS
# ============================================================

def calculate_class_weights(dataframe, label_map):

    counts = np.zeros(len(label_map), dtype=np.int64)

    for label, index in label_map.items():
        counts[index] = (dataframe["label"] == label).sum()

    if np.any(counts == 0):
        raise ValueError(
            "At least one class has no training examples."
        )

    weights = len(dataframe) / (len(label_map) * counts)

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )


# ============================================================
# 8. TRAINING FUNCTION
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    class_weights,
    model_name,
    class_names
):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    patience_counter = 0

    history = {
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(EPOCHS):

        # -------------------------
        # Training
        # -------------------------

        model.train()

        running_train_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_train_loss += loss.item() * images.size(0)

        train_loss = (
            running_train_loss / len(train_loader.dataset)
        )

        # -------------------------
        # Validation
        # -------------------------

        model.eval()

        running_val_loss = 0.0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                loss = criterion(outputs, labels)

                running_val_loss += loss.item() * images.size(0)

        val_loss = (
            running_val_loss / len(val_loader.dataset)
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        scheduler.step(val_loss)

        print(
            f"{model_name} | "
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        # -------------------------
        # Early stopping
        # -------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("Early stopping triggered.")
            break

    # Restore best validation checkpoint.
    model.load_state_dict(best_state)

    # Save checkpoint and useful metadata.
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "image_size": IMAGE_SIZE,
        "architecture": "ChestCNN",
        "normalization_mean": [0.5],
        "normalization_std": [0.5]
    }

    torch.save(
        checkpoint,
        os.path.join(MODEL_DIR, f"{model_name}.pth")
    )

    # Plot training and validation losses.
    plt.figure(figsize=(8, 5))

    plt.plot(history["train_loss"], label="Training Loss")
    plt.plot(history["val_loss"], label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model_name}: Training History")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(RESULT_DIR, f"{model_name}_loss.png")
    )

    plt.close()

    return model, history


# ============================================================
# 9. PREDICTION FUNCTION
# ============================================================

def predict_model(model, data_loader):

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(device)

            outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1)

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(labels.numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    return (
        np.array(all_labels),
        np.array(all_predictions),
        np.array(all_probabilities)
    )


# ============================================================
# 10. EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model,
    test_loader,
    class_names,
    model_name
):

    y_true, y_pred, probabilities = predict_model(
        model,
        test_loader
    )

    print(f"\n{'=' * 55}")
    print(f"RESULTS: {model_name}")
    print(f"{'=' * 55}")

    print("Accuracy:", accuracy_score(y_true, y_pred))

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULT_DIR,
            f"{model_name}_confusion_matrix.png"
        )
    )

    plt.close()

    return y_true, y_pred, probabilities


# ============================================================
# 11. STAGE 1: NORMAL VS. ABNORMAL
# ============================================================

print("\n\nTRAINING STAGE 1: NORMAL VS. ABNORMAL")

binary_map = {
    "normal": 0,
    "disease_a": 1,
    "disease_b": 1,
    "disease_c": 1
}

binary_names = [
    "normal",
    "abnormal"
]

binary_train_loader, binary_val_loader, binary_test_loader = (
    create_loaders(
        train_df,
        val_df,
        test_df,
        binary_map
    )
)

binary_weights = calculate_class_weights(
    train_df,
    binary_map
)

binary_model = ChestCNN(num_classes=2)

binary_model, binary_history = train_model(
    binary_model,
    binary_train_loader,
    binary_val_loader,
    binary_weights,
    "stage1_binary",
    binary_names
)

binary_results = evaluate_model(
    binary_model,
    binary_test_loader,
    binary_names,
    "stage1_binary"
)


# ============================================================
# 12. STAGE 2: DISEASE A VS. B VS. C
# ============================================================

print("\n\nTRAINING STAGE 2: DISEASE CLASSIFICATION")

disease_map = {
    "disease_a": 0,
    "disease_b": 1,
    "disease_c": 2
}

disease_names = [
    "disease_a",
    "disease_b",
    "disease_c"
]

# Use only abnormal images.
disease_train_df = train_df[
    train_df["label"] != "normal"
].reset_index(drop=True)

disease_val_df = val_df[
    val_df["label"] != "normal"
].reset_index(drop=True)

disease_test_df = test_df[
    test_df["label"] != "normal"
].reset_index(drop=True)

disease_train_loader, disease_val_loader, disease_test_loader = (
    create_loaders(
        disease_train_df,
        disease_val_df,
        disease_test_df,
        disease_map
    )
)

disease_weights = calculate_class_weights(
    disease_train_df,
    disease_map
)

disease_model = ChestCNN(num_classes=3)

disease_model, disease_history = train_model(
    disease_model,
    disease_train_loader,
    disease_val_loader,
    disease_weights,
    "stage2_disease",
    disease_names
)

disease_results = evaluate_model(
    disease_model,
    disease_test_loader,
    disease_names,
    "stage2_disease"
)


# ============================================================
# 13. END-TO-END HIERARCHICAL EVALUATION
# ============================================================

print("\n\nEVALUATING COMPLETE HIERARCHICAL MODEL")

# Get Stage 1 probabilities for every test image.
y_binary, pred_binary, prob_binary = predict_model(
    binary_model,
    binary_test_loader
)

# Get Stage 2 probabilities for every test image,
# including only abnormal test images.
y_disease, pred_disease, prob_disease = predict_model(
    disease_model,
    disease_test_loader
)

# Four-class output order:
# 0 = normal
# 1 = disease_a
# 2 = disease_b
# 3 = disease_c

hierarchical_probabilities = np.zeros(
    (len(test_df), 4)
)

# Stage 1 normal probability.
hierarchical_probabilities[:, 0] = prob_binary[:, 0]

# Stage 1 abnormal probability multiplied by
# Stage 2 conditional disease probabilities.
abnormal_indices = np.where(
    test_df["label"].to_numpy() != "normal"
)[0]

hierarchical_probabilities[abnormal_indices, 1:] = (
    prob_binary[abnormal_indices, 1:2] * prob_disease
)

hierarchical_predictions = np.argmax(
    hierarchical_probabilities,
    axis=1
)

four_class_map = {
    "normal": 0,
    "disease_a": 1,
    "disease_b": 2,
    "disease_c": 3
}

y_four_class = (
    test_df["label"]
    .map(four_class_map)
    .to_numpy()
)

print("\nHierarchical four-class accuracy:")

print(
    accuracy_score(
        y_four_class,
        hierarchical_predictions
    )
)

print(
    classification_report(
        y_four_class,
        hierarchical_predictions,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        zero_division=0
    )
)

hierarchical_cm = confusion_matrix(
    y_four_class,
    hierarchical_predictions,
    labels=[0, 1, 2, 3]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=hierarchical_cm,
    display_labels=CLASS_NAMES
)

fig, ax = plt.subplots(figsize=(8, 7))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("Hierarchical Model: Four-Class Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "hierarchical_confusion_matrix.png"
    )
)

plt.close()


# ============================================================
# 14. DIRECT FOUR-CLASS CNN BASELINE
# ============================================================

print("\n\nTRAINING DIRECT FOUR-CLASS CNN")

four_class_map = {
    "normal": 0,
    "disease_a": 1,
    "disease_b": 2,
    "disease_c": 3
}

direct_train_loader, direct_val_loader, direct_test_loader = (
    create_loaders(
        train_df,
        val_df,
        test_df,
        four_class_map
    )
)

direct_weights = calculate_class_weights(
    train_df,
    four_class_map
)

direct_model = ChestCNN(num_classes=4)

direct_model, direct_history = train_model(
    direct_model,
    direct_train_loader,
    direct_val_loader,
    direct_weights,
    "direct_four_class",
    CLASS_NAMES
)

direct_results = evaluate_model(
    direct_model,
    direct_test_loader,
    CLASS_NAMES,
    "direct_four_class"
)


# ============================================================
# 15. FINAL COMPARISON
# ============================================================

hierarchical_accuracy = accuracy_score(
    y_four_class,
    hierarchical_predictions
)

direct_accuracy = accuracy_score(
    direct_results[0],
    direct_results[1]
)

comparison = pd.DataFrame({
    "Model": [
        "Hierarchical CNN",
        "Direct Four-Class CNN"
    ],
    "Test Accuracy": [
        hierarchical_accuracy,
        direct_accuracy
    ]
})

print("\nFINAL MODEL COMPARISON")
print(comparison)

comparison.to_csv(
    os.path.join(RESULT_DIR, "model_comparison.csv"),
    index=False
)

print("\nPipeline completed.")
print("Saved models in:", MODEL_DIR)
print("Saved evaluation results in:", RESULT_DIR)