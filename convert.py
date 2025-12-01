import torch
import torch.nn as nn
import os
import tempfile
import shutil

# Check if model file exists
if not os.path.exists('partBmodel_best.pth.tar'):
    print("ERROR: partBmodel_best.pth.tar not found!")
    exit()

# Define CSRNet architecture
class CSRNet(nn.Module):
    def __init__(self):
        super(CSRNet, self).__init__()
        self.frontend = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True)
        )
        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=2, dilation=2), nn.ReLU(inplace=True)
        )
        self.output_layer = nn.Conv2d(64, 1, 1)
        
    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x

print("="*60)
print("ALTERNATIVE METHOD: PyTorch → ONNX → TFLite")
print("="*60)

# Load PyTorch model
print("\n[1/4] Loading PyTorch model...")
model = CSRNet()
checkpoint = torch.load('partBmodel_best.pth.tar', map_location='cpu', weights_only=False)
if 'state_dict' in checkpoint:
    model.load_state_dict(checkpoint['state_dict'])
else:
    model.load_state_dict(checkpoint)
model.eval()
print("✓ PyTorch model loaded")

# Export to ONNX with fixed input shape (more compatible)
print("\n[2/4] Exporting to ONNX (fixed shape for better compatibility)...")
dummy_input = torch.randn(1, 3, 224, 224)
onnx_path = "csrnet.onnx"

torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=13,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output']
)
print(f"✓ ONNX saved: {onnx_path}")

# Try automated conversion
print("\n[3/4] Attempting TFLite conversion...")

conversion_success = False

# Method 1: Try AI Edge Torch (Google's official PyTorch to TFLite)
try:
    print("\n  Trying Method 1: AI Edge Torch...")
    import ai_edge_torch
    
    edge_model = ai_edge_torch.convert(model.eval(), (dummy_input,))
    edge_model.export("csrnet.tflite")
    conversion_success = True
    print("  ✓ SUCCESS with AI Edge Torch!")
    
except ImportError:
    print("  ⚠ AI Edge Torch not installed")
    print("    Install: pip install ai-edge-torch")
except Exception as e:
    print(f"  ✗ Failed: {e}")

# Method 2: Try nobuco (another converter)
if not conversion_success:
    try:
        print("\n  Trying Method 2: Nobuco...")
        import nobuco
        from nobuco import ChannelOrder, ChannelOrderingStrategy
        import tensorflow as tf
        
        keras_model = nobuco.pytorch_to_keras(
            model,
            args=[dummy_input],
            inputs_channel_order=ChannelOrder.TENSORFLOW,
        )
        
        converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        
        with open("csrnet.tflite", "wb") as f:
            f.write(tflite_model)
        
        conversion_success = True
        print("  ✓ SUCCESS with Nobuco!")
        
    except ImportError:
        print("  ⚠ Nobuco not installed")
        print("    Install: pip install nobuco")
    except Exception as e:
        print(f"  ✗ Failed: {e}")

# Method 3: Manual instructions
if not conversion_success:
    print("\n[4/4] Automatic conversion failed. Manual options:")
    print("\n📦 OPTION A: Install dependencies and retry")
    print("   pip install ai-edge-torch")
    print("   OR")
    print("   pip install nobuco tensorflow")
    
    print("\n🌐 OPTION B: Use online converter (EASIEST)")
    print("   1. Go to: https://convertmodel.com/")
    print("   2. Upload: csrnet.onnx")
    print("   3. Select: TensorFlow Lite")
    print("   4. Download: csrnet.tflite")
    
    print("\n🛠️ OPTION C: Use Netron + manual export")
    print("   1. Install: pip install tf_keras tensorflow")
    print("   2. Run: onnx2tf -i csrnet.onnx -o csrnet_tf_model")
    print("   3. Run the savedmodel_to_tflite.py script")
    
    print("\n💡 RECOMMENDED: Use Option B (online converter)")
    print("   It's the fastest and most reliable method!")
else:
    tflite_size = os.path.getsize("csrnet.tflite") / (1024 * 1024)
    onnx_size = os.path.getsize(onnx_path) / (1024 * 1024)
    
    print("\n" + "="*60)
    print("✓ CONVERSION COMPLETE!")
    print("="*60)
    print(f"\nGenerated files:")
    print(f"  • {onnx_path} ({onnx_size:.2f} MB)")
    print(f"  • csrnet.tflite ({tflite_size:.2f} MB)")
    print(f"\n📱 csrnet.tflite is ready for mobile deployment!")

print("\n" + "="*60)