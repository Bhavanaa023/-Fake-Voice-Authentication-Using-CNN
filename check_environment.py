"""Check environment and diagnose issues."""

print("="*60)
print("Environment Diagnostic")
print("="*60)

# Check Python version
import sys
print(f"\nPython version: {sys.version}")

# Check TensorFlow
print("\n1. Checking TensorFlow...")
try:
    import tensorflow as tf
    print(f"   [OK] TensorFlow version: {tf.__version__}")
    print(f"   [OK] TensorFlow location: {tf.__file__}")
    
    # Check keras
    if hasattr(tf, 'keras'):
        print(f"   [OK] tf.keras available")
        try:
            print(f"   [OK] Keras version: {tf.keras.__version__}")
        except:
            pass
    else:
        print(f"   [ERROR] tf.keras NOT available")
    
    # Try alternative imports
    try:
        import keras
        print(f"   [OK] Standalone keras available: {keras.__version__}")
    except:
        print(f"   [WARN] Standalone keras not available")
        
except ImportError as e:
    print(f"   [ERROR] TensorFlow not installed: {e}")
except Exception as e:
    print(f"   [ERROR] TensorFlow error: {e}")

# Check h5py
print("\n2. Checking h5py...")
try:
    import h5py
    print(f"   [OK] h5py version: {h5py.__version__}")
    print(f"   [OK] h5py location: {h5py.__file__}")
    
    # Test h5py.File
    if hasattr(h5py, 'File'):
        print(f"   [OK] h5py.File available")
    else:
        print(f"   [ERROR] h5py.File NOT available")
        print(f"   Available attributes: {[x for x in dir(h5py) if not x.startswith('_')]}")
        
except ImportError as e:
    print(f"   [ERROR] h5py not installed: {e}")
except Exception as e:
    print(f"   [ERROR] h5py error: {e}")
    import traceback
    traceback.print_exc()

# Check if model file exists
print("\n3. Checking model file...")
import os
MODEL_PATH = 'models/vgg16_voice_auth.h5'
if os.path.exists(MODEL_PATH):
    size = os.path.getsize(MODEL_PATH) / (1024 * 1024)  # MB
    print(f"   [OK] Model file exists: {MODEL_PATH}")
    print(f"   [OK] File size: {size:.2f} MB")
else:
    print(f"   [ERROR] Model file not found: {MODEL_PATH}")

print("\n" + "="*60)

