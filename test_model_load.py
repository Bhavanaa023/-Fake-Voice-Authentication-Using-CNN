"""Test if the model can be loaded after fix."""

import tensorflow as tf
import os

MODEL_PATH = 'models/vgg16_voice_auth.h5'

print("="*60)
print("Testing Model Load")
print("="*60)

try:
    print("\n1. Attempting to load model...")
    print(f"   Model path: {MODEL_PATH}")
    print(f"   File exists: {os.path.exists(MODEL_PATH)}")
    
    if os.path.exists(MODEL_PATH):
        size = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        print(f"   File size: {size:.2f} MB")
    
    # Try loading with different methods
    model = None
    
    # Method 1: Try with safe_mode=False
    try:
        print("\n   Trying: load_model with safe_mode=False...")
        model = tf.keras.models.load_model(MODEL_PATH, compile=False, safe_mode=False)
        print("   [SUCCESS] Model loaded with safe_mode=False!")
    except TypeError:
        # safe_mode doesn't exist in this TF version
        try:
            print("   Trying: load_model (standard)...")
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            print("   [SUCCESS] Model loaded successfully!")
        except Exception as e:
            print(f"   [ERROR] Standard load failed: {e}")
    except Exception as e:
        print(f"   [ERROR] Load with safe_mode=False failed: {e}")
        # Try standard method
        try:
            print("   Trying: load_model (standard)...")
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            print("   [SUCCESS] Model loaded successfully!")
        except Exception as e2:
            print(f"   [ERROR] Standard load also failed: {e2}")
    
    if model is not None:
        print("\n2. Model Summary:")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        print(f"   Number of layers: {len(model.layers)}")
        print("\n" + "="*60)
        print("[SUCCESS] Model can be loaded!")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("[ERROR] Model could not be loaded")
        print("="*60)
        print("\nThe batch_shape issue might be in a different location.")
        print("Let's inspect the model config directly...")
        
        # Inspect the H5 file
        import h5py
        import json
        
        with h5py.File(MODEL_PATH, 'r') as f:
            if 'model_config' in f.attrs:
                config_str = f.attrs['model_config']
                if isinstance(config_str, bytes):
                    config_str = config_str.decode('utf-8')
                config = json.loads(config_str)
                
                # Search for batch_shape in the config
                def find_batch_shape(obj, path=""):
                    found = []
                    if isinstance(obj, dict):
                        if 'batch_shape' in obj:
                            found.append((path, obj['batch_shape']))
                        if 'config' in obj and 'batch_shape' in obj['config']:
                            found.append((path + ".config", obj['config']['batch_shape']))
                        for key, value in obj.items():
                            found.extend(find_batch_shape(value, f"{path}.{key}" if path else key))
                    elif isinstance(obj, list):
                        for i, item in enumerate(obj):
                            found.extend(find_batch_shape(item, f"{path}[{i}]"))
                    return found
                
                batch_shapes = find_batch_shape(config)
                if batch_shapes:
                    print(f"\nFound {len(batch_shapes)} batch_shape entries:")
                    for path, shape in batch_shapes[:5]:  # Show first 5
                        print(f"   {path}: {shape}")
                else:
                    print("\nNo batch_shape found in config (might be in layer definitions)")

except Exception as e:
    print(f"\n[ERROR] Unexpected error: {e}")
    import traceback
    traceback.print_exc()













