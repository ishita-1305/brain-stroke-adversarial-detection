import torch
import torch.nn as nn

def get_clipping_bounds(mean, std, device):
    mean_t = torch.tensor(mean).view(1,3,1,1).to(device)
    std_t = torch.tensor(std).view(1,3,1,1).to(device)

    min_clip = (0 - mean_t) / std_t
    max_clip = (1 - mean_t) / std_t

    return min_clip, max_clip


def fgsm_attack(model, image, label, epsilon, min_clip, max_clip):
    image_adv = image.clone().detach().requires_grad_(True)

    model.zero_grad()
    output = model(image_adv)
    loss = nn.CrossEntropyLoss()(output, label)
    loss.backward()

    grad = image_adv.grad.sign()
    attacked = image_adv + epsilon * grad

    attacked = torch.max(torch.min(attacked, max_clip), min_clip)
    return attacked.detach()


def pgd_attack(model, image, label, epsilon, alpha, steps, min_clip, max_clip):
    adv = image.clone().detach()

    for _ in range(steps):
        adv.requires_grad = True

        output = model(adv)
        loss = nn.CrossEntropyLoss()(output, label)
        loss.backward()

        grad = adv.grad.sign()
        adv = adv + alpha * grad

        delta = torch.clamp(adv - image, -epsilon, epsilon)
        adv = image + delta

        adv = torch.max(torch.min(adv, max_clip), min_clip).detach()

    return adv
