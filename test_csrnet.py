import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2
import numpy as np
import matplotlib.pyplot as plt


# -----------------------------------------------------------
# 1. LOAD CSRNet MODEL
# -----------------------------------------------------------

class CSRNet(nn.Module):
    def __init__(self):
        super(CSRNet, self).__init__()
        from torchvision import models

        frontend_layers = list(models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_FEATURES).features.children())
        self.frontend = nn.Sequential(*frontend_layers[:23])

        def make_layers(cfg):
            layers = []
            in_channels = 512
            for v in cfg:
                if v == 'M':
                    layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
                else:
                    conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
                    layers += [conv2d, nn.ReLU(inplace=True)]
                    in_channels = v
            layers.append(nn.Conv2d(512, 1, kernel_size=1))
            return nn.Sequential(*layers)

        # CSRNet dilation backend
        self.backend = make_layers([512, 512, 512, 256, 128, 64])

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        return x


def load_model(model_path="csrnet.pt"):
    print("Loading CSRNet model...")
    
    try:
        # Try loading as TorchScript first (your current model format)
        model = torch.jit.load(model_path, map_location="cpu")
        print("Model loaded as TorchScript!")
    except Exception as e:
        print(f"TorchScript loading failed: {e}")
        print("Trying to load as state_dict...")
        
        # Fallback: try loading as state_dict
        model = CSRNet()
        state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        print("Model loaded as state_dict!")
    
    model.eval()
    return model


# -----------------------------------------------------------
# 2. PREPROCESS IMAGE
# -----------------------------------------------------------

def preprocess(img):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],    # VGG mean
            std=[0.229, 0.224, 0.225]      # VGG std
        )
    ])

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img).unsqueeze(0)
    return img_tensor


# -----------------------------------------------------------
# 3. RUN INFERENCE
# -----------------------------------------------------------

def run_inference(model, image_path):
    print("\nRunning inference on:", image_path)

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("ERROR: Could not load image.")

    H, W = img.shape[:2]

    # Preprocess
    img_tensor = preprocess(img)

    # Forward pass
    with torch.no_grad():
        density_map = model(img_tensor)

    density = density_map.squeeze().cpu().numpy()
    count = np.sum(density)

    print(f"Estimated crowd count: {count:.2f}")

    # -------------------------------------------------------
    # Visualization
    # -------------------------------------------------------
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Input Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(density, cmap="jet")
    plt.title(f"Density Map — Count: {count:.2f}")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    return count


# -----------------------------------------------------------
# 4. MAIN
# -----------------------------------------------------------

if __name__ == "__main__":
    MODEL_PATH = "csrnet.pt"     # Put your model file here
    IMAGE_PATH = "gettyimages-79378066-612x612.jpg"  # Put any image to test

    model = load_model(MODEL_PATH)
    run_inference(model, IMAGE_PATH)