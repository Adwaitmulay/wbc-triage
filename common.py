import numpy as np, torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib
matplotlib.use("Agg")
from matplotlib import cm

CLASSES = ["Normal", "Cancerous"]  # 0, 1
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def get_tf(train, size=224):
    if train:
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            transforms.ColorJitter(0.15, 0.15, 0.1, 0.02),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return transforms.Compose([transforms.Resize((size, size)),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

def build_model(name, pretrained=True):
    if name == "resnet50":
        m = models.resnet50(weights="DEFAULT" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights="DEFAULT" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    elif name == "densenet121":
        m = models.densenet121(weights="DEFAULT" if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, 2)
    else:
        raise ValueError(name)
    return m

def target_layer(m, name):
    if name == "resnet50": return m.layer4[-1]
    return m.features[-1]

class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._fwd)
    def _fwd(self, mod, inp, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))
    def __call__(self, x, cls=1):
        self.model.eval(); self.model.zero_grad()
        out = self.model(x)
        out[:, cls].sum().backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, torch.softmax(out, 1)[0].detach().cpu().numpy()

def overlay(img: Image.Image, cam, alpha=0.45, size=224):
    base = np.array(img.convert("RGB").resize((size, size))) / 255.0
    heat = cm.jet(cam)[..., :3]
    return (np.clip((1 - alpha) * base + alpha * heat, 0, 1) * 255).astype(np.uint8)
