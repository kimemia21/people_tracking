import tensorflow as tf
import os

print("="*60)
print("Converting TensorFlow SavedModel to TFLite")
print("="*60)

# Check if SavedModel exists
saved_model_path = "csrnet_tf_model"
if not os.path.exists(saved_model_path):
    print(f"\n❌ ERROR: {saved_model_path} not found!")
    print("First run: onnx2tf -i csrnet.onnx -o csrnet_tf_model")
    exit()

print(f"\n✓ Found SavedModel at: {saved_model_path}")

# Convert to TFLite
print("\nConverting to TFLite...")
try:
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
    
    # Enable optimizations
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Support both TFLite built-in ops and TensorFlow ops
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]
    
    # Allow custom ops if needed
    converter.allow_custom_ops = True
    
    # Convert
    tflite_model = converter.convert()
    
    # Save the model
    tflite_path = "csrnet.tflite"
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    # Get file size
    tflite_size = os.path.getsize(tflite_path) / (1024 * 1024)
    
    print("\n" + "="*60)
    print("✓ CONVERSION COMPLETE!")
    print("="*60)
    print(f"\nOutput file: {tflite_path} ({tflite_size:.2f} MB)")
    print(f"\n📱 Ready for mobile deployment (Android/iOS)")
    print("\nTo test the model:")
    print("  import tensorflow as tf")
    print(f"  interpreter = tf.lite.Interpreter(model_path='{tflite_path}')")
    print("  interpreter.allocate_tensors()")
    
except Exception as e:
    print(f"\n❌ Conversion failed: {e}")
    print("\nTroubleshooting:")
    print("  1. Ensure SavedModel is valid:")
    print("     saved_model_cli show --dir csrnet_tf_model --all")
    print("\n  2. Try without optimizations:")
    print("     (edit script and remove converter.optimizations line)")
    print("\n  3. Check TensorFlow version:")
    print("     pip install --upgrade tensorflow")