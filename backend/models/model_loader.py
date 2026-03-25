import torch
import torch.nn as nn
from torchvision import models

def load_model(path, device):
    ckpt = torch.load(path, map_location=device)

    if ckpt["model_name"] == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(ckpt["class_to_idx"]))
    else:
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, len(ckpt["class_to_idx"]))

    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    return model, ckpt
