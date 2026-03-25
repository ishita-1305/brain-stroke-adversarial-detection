import base64
import io
from torchvision import transforms

def tensor_to_base64(tensor, mean, std):
    mean = tensor.new_tensor(mean).view(1,3,1,1)
    std = tensor.new_tensor(std).view(1,3,1,1)

    img = tensor * std + mean
    img = img.clamp(0,1)

    img = transforms.ToPILImage()(img.squeeze().cpu())

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()
