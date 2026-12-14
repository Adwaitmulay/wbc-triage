import gc
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

torch.set_num_threads(1)

CLASSES = ["Normal", "Cancerous"]  # 0, 1
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_tf(train, size=224):
    if train:
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            transforms.ColorJitter(0.15, 0.15, 0.1, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def build_model(name, pretrained=True):
    if name == "resnet50":
        model = models.resnet50(weights="DEFAULT" if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights="DEFAULT" if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    elif name == "densenet121":
        model = models.densenet121(weights="DEFAULT" if pretrained else None)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
    else:
        raise ValueError(f"Unsupported model architecture: {name}")
    return model


def target_layer(model, name):
    if name == "resnet50":
        return model.layer4[-1]
    return model.features[-1]


def load_model(path="best_model.pt"):
    """Load the CPU checkpoint with memory mapping, then release it immediately."""
    torch.set_num_threads(1)
    checkpoint = torch.load(
        path,
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    arch = checkpoint["arch"]
    threshold = float(checkpoint["threshold"])
    model = build_model(arch, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    # Keep the checkpoint metadata on the model without retaining the checkpoint.
    model.wbc_arch = arch
    model.wbc_threshold = threshold
    del checkpoint
    gc.collect()
    return model


class GradCAM:
    """Memory-lean Grad-CAM; ResNet gradients are restricted to the final layer4 block."""

    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        self.grads = None
        self.lean_resnet = hasattr(model, "layer4") and layer is model.layer4[-1]
        if not self.lean_resnet:
            layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inputs, output):
        self.acts = output
        output.register_hook(lambda grad: setattr(self, "grads", grad))

    def __call__(self, x, cls=1):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        if self.lean_resnet:
            model = self.model
            # The early ResNet blocks need no gradients for Grad-CAM.
            with torch.no_grad():
                h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
                h = model.layer1(h)
                h = model.layer2(h)
                h = model.layer3(h)
                for block in model.layer4[:-1]:
                    h = block(h)
                activations = model.layer4[-1](h)

            activations = activations.detach().requires_grad_(True)
            with torch.enable_grad():
                output = model.fc(torch.flatten(model.avgpool(activations), 1))
                output[:, cls].sum().backward()
            gradients = activations.grad
        else:
            with torch.enable_grad():
                output = self.model(x)
                output[:, cls].sum().backward()
            activations, gradients = self.acts, self.grads

        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM did not capture activations and gradients.")

        weights = gradients.mean((2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        probabilities = torch.softmax(output.detach(), dim=1)[0].cpu().numpy()
        return cam, probabilities


def _blue_to_red(values):
    """Small NumPy-only jet-like colour map; avoids importing matplotlib."""
    values = np.clip(values, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
    return np.stack([red, green, blue], axis=-1)


def overlay(img: Image.Image, cam, alpha=0.45, size=224):
    base = np.asarray(img.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    heat = _blue_to_red(cam)
    blended = np.clip((1.0 - alpha) * base + alpha * heat, 0.0, 1.0)
    return (blended * 255).astype(np.uint8)
