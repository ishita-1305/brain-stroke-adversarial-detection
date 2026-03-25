MODEL_PATHS = {
    "resnet": "artifacts/resnet50_best.pth",
    "densenet": "artifacts/densenet121_best.pth"
}

DEVICE = "cuda"  # will fallback in code

EPSILON = 0.01
PGD_EPSILON = 0.03
PGD_ALPHA = 0.007
PGD_STEPS = 10
