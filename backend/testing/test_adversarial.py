import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import time

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from adversarial.attacks import fgsm_attack, get_clipping_bounds

DATA_DIR = "data"
BATCH_SIZE = 4
IMAGE_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

EPSILON = 0.01

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

dataset = datasets.ImageFolder(DATA_DIR, transform=transform)

print(f"\nTotal Images: {len(dataset)}")

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)

print(f"Total Batches: {len(loader)}")

def load_model(model_path):
    print(f"\nLoading model: {model_path}")

    checkpoint = torch.load(model_path, map_location=DEVICE)

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_to_idx"]))

    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully")

    return model

def evaluate(model, loader, attack=False, desc=""):
    all_preds = []
    all_labels = []

    min_clip, max_clip = get_clipping_bounds(MEAN, STD, DEVICE)

    total_batches = len(loader)
    start_time = time.time()

    print(f"\nStarting: {desc}")

    for i, (images, labels) in enumerate(tqdm(loader, desc=desc)):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        if attack:
            images = fgsm_attack(model, images, labels, EPSILON, min_clip, max_clip)

        with torch.no_grad():
            outputs = model(images)

        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        if i % 50 == 0:
            print(f"[{desc}] Batch {i}/{total_batches}")

    end_time = time.time()
    print(f"{desc} completed in {end_time - start_time:.2f} sec")

    acc = accuracy_score(all_labels, all_preds)
    print(f"{desc} Accuracy: {acc:.4f}")

    return acc

if __name__ == "__main__":

    print("STARTING EVALUATION")

    baseline_model = load_model("artifacts/resnet50_baseline.pth")
    adv_model = load_model("artifacts/resnet50_adv.pth")

    print("\nBASELINE MODEL")

    clean_acc_base = evaluate(
        baseline_model,
        loader,
        attack=False,
        desc="Baseline Clean"
    )

    adv_acc_base = evaluate(
        baseline_model,
        loader,
        attack=True,
        desc="Baseline FGSM"
    )

    print(f"\n BASELINE RESULTS")
    print(f"Clean Accuracy: {clean_acc_base:.4f}")
    print(f"Adversarial Accuracy: {adv_acc_base:.4f}")

    print("\nADVERSARIAL MODEL")

    clean_acc_adv = evaluate(
        adv_model,
        loader,
        attack=False,
        desc="AdvModel Clean"
    )

    adv_acc_adv = evaluate(
        adv_model,
        loader,
        attack=True,
        desc="AdvModel FGSM"
    )

    print(f"\nADVERSARIAL MODEL RESULTS")
    print(f"Clean Accuracy: {clean_acc_adv:.4f}")
    print(f"Adversarial Accuracy: {adv_acc_adv:.4f}")

    print("EVALUATION COMPLETE")
