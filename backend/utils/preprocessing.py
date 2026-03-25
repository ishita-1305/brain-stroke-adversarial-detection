from torchvision import transforms

def get_transform(ckpt):
    return transforms.Compose([
        transforms.Resize((ckpt["image_size"], ckpt["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"])
    ])
