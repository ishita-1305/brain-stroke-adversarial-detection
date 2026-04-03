MODEL_PATHS = {
    "resnet_baseline": "artifacts/resnet50_baseline.pth",
    "resnet_adv": "artifacts/resnet50_adv.pth",
    "densenet_baseline": "artifacts/densenet121_baseline.pth",
    "densenet_adv": "artifacts/densenet121_adv.pth"
}

DEVICE = "cuda"

EPSILON = 0.01
PGD_EPSILON = 0.03
PGD_ALPHA = 0.007
PGD_STEPS = 10
