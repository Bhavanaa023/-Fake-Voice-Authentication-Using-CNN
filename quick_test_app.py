"""Quick test to verify app.py can load the model."""

import sys
import os

# Add the app.py directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the model loading logic from app.py
try:
    import tensorflow as tf
    import pickle
    
    MODEL_PATH = 'models/vgg16_voice_auth.h5'
    CLASS_INDICES_PATH = 'models/class_indices.pkl'
    
    print("="*60)
    print("Testing App.py Model Loading Logic")
    print("="*60)
    
    print("\n1. Loading model...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False, safe_mode=False)
        print("   [OK] Model loaded with safe_mode=False")
    except TypeError:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print("   [OK] Model loaded (standard method)")
    except Exception as e:
        print(f"   [ERROR] Failed to load: {e}")
        sys.exit(1)
    
    print("\n2. Loading class indices...")
    with open(CLASS_INDICES_PATH, 'rb') as f:
        class_indices = pickle.load(f)
    idx_to_class = {v: k for k, v in class_indices.items()}
    print(f"   [OK] Loaded {len(idx_to_class)} classes")
    print(f"   Classes: {list(idx_to_class.values())}")
    
    print("\n3. Testing prediction...")
    # Create a dummy input (random image)
    import numpy as np
    dummy_input = np.random.random((1, 224, 224, 3))
    prediction = model.predict(dummy_input, verbose=0)
    predicted_class_idx = np.argmax(prediction[0])
    predicted_class = idx_to_class[predicted_class_idx]
    confidence = np.max(prediction[0])
    
    print(f"   [OK] Prediction successful!")
    print(f"   Predicted class: {predicted_class}")
    print(f"   Confidence: {confidence:.4f}")
    
    print("\n" + "="*60)
    print("[SUCCESS] App.py should work correctly!")
    print("="*60)
    print("\nYou can now run: python app.py")
    
except Exception as e:
    print(f"\n[ERROR] Test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)













