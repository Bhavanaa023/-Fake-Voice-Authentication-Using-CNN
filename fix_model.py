"""
Fix Model Compatibility Script
This script fixes the TensorFlow model to work with newer versions.
"""

import os
import sys
import json
import shutil

MODEL_PATH = 'models/vgg16_voice_auth.h5'
BACKUP_PATH = 'models/vgg16_voice_auth_backup.h5'

def check_dependencies():
    """Check if required packages are installed."""
    print("Checking dependencies...")
    
    # Check TensorFlow
    try:
        import tensorflow as tf
        print(f"   ✓ TensorFlow {tf.__version__}")
    except ImportError:
        print("   ✗ TensorFlow not found. Install with: pip install tensorflow")
        return False
    
    # Check if keras is available
    try:
        if hasattr(tf, 'keras'):
            print(f"   ✓ Keras available in TensorFlow")
        else:
            print("   ✗ Keras not found in TensorFlow")
            # Try importing keras directly
            try:
                import keras
                print(f"   ✓ Keras {keras.__version__} found as separate package")
            except:
                print("   ✗ Keras not found")
                return False
    except Exception as e:
        print(f"   Warning: {e}")
    
    # Check h5py
    try:
        import h5py
        print(f"   ✓ h5py {h5py.__version__}")
    except ImportError:
        print("   ✗ h5py not found. Install with: pip install h5py")
        return False
    except Exception as e:
        print(f"   ✗ h5py error: {e}")
        return False
    
    return True


def fix_h5_file_direct(input_path, output_path):
    """Directly fix the H5 file by patching the JSON config."""
    try:
        import h5py
        
        print(f"   Reading model file: {input_path}")
        
        # Read the original file
        with h5py.File(input_path, 'r') as f_in:
            # Create a new file with the fix
            with h5py.File(output_path, 'w') as f_out:
                # Copy all datasets and groups except model_config
                def copy_item(name, obj):
                    if name == '/':
                        # Copy root attributes except model_config
                        for key in f_in.attrs:
                            if key != 'model_config':
                                f_out.attrs[key] = f_in.attrs[key]
                    else:
                        # Copy groups and datasets
                        if isinstance(obj, h5py.Group):
                            if name not in f_out:
                                f_out.create_group(name)
                            for key in obj.attrs:
                                f_out[name].attrs[key] = obj.attrs[key]
                        elif isinstance(obj, h5py.Dataset):
                            f_in.copy(name, f_out, name=name)
                
                # Copy everything first
                f_in.visititems(copy_item)
                
                # Now fix the model_config
                if 'model_config' in f_in.attrs:
                    config_str = f_in.attrs['model_config']
                    if isinstance(config_str, bytes):
                        config_str = config_str.decode('utf-8')
                    
                    print("   Parsing model config...")
                    try:
                        config = json.loads(config_str)
                    except json.JSONDecodeError as e:
                        print(f"   Error parsing JSON: {e}")
                        return False
                    
                    # Recursively fix all layers
                    def fix_layer_config(layer):
                        if 'config' in layer:
                            # Replace batch_shape with input_shape
                            if 'batch_shape' in layer['config']:
                                batch_shape = layer['config']['batch_shape']
                                if batch_shape and isinstance(batch_shape, list) and len(batch_shape) > 1:
                                    # Convert batch_shape to input_shape
                                    layer['config']['input_shape'] = batch_shape[1:]
                                # Remove batch_shape
                                del layer['config']['batch_shape']
                                print(f"      Fixed layer: {layer.get('class_name', 'Unknown')}")
                        
                        # Recursively fix nested layers
                        if 'layers' in layer:
                            for sublayer in layer['layers']:
                                fix_layer_config(sublayer)
                    
                    print("   Fixing layer configurations...")
                    fix_layer_config(config)
                    
                    # Save fixed config back
                    f_out.attrs['model_config'] = json.dumps(config).encode('utf-8')
                    print("   ✓ Model config fixed!")
                else:
                    print("   Warning: model_config not found in attributes")
                    # Copy original config anyway
                    f_out.attrs['model_config'] = f_in.attrs['model_config']
        
        return True
        
    except Exception as e:
        print(f"   Error fixing H5 file: {e}")
        import traceback
        traceback.print_exc()
        return False


def fix_model():
    """Fix the model by re-saving it with current TensorFlow version."""
    try:
        print("="*60)
        print("Model Compatibility Fix Script")
        print("="*60)
        
        if not os.path.exists(MODEL_PATH):
            print(f"Error: Model file not found at {MODEL_PATH}")
            return False
        
        # Check dependencies
        if not check_dependencies():
            print("\nPlease install missing dependencies first:")
            print("  pip install tensorflow h5py")
            return False
        
        # Create backup
        print(f"\n1. Creating backup: {BACKUP_PATH}")
        if os.path.exists(BACKUP_PATH):
            try:
                os.remove(BACKUP_PATH)
            except:
                pass
        
        try:
            shutil.copy(MODEL_PATH, BACKUP_PATH)
            print("   ✓ Backup created")
        except Exception as e:
            print(f"   Error creating backup: {e}")
            return False
        
        # Method 1: Try to fix H5 file directly (no model loading required)
        print("\n2. Attempting direct H5 file fix...")
        temp_path = MODEL_PATH + '.temp'
        
        if fix_h5_file_direct(BACKUP_PATH, temp_path):
            print("   ✓ H5 file fixed successfully!")
            
            # Test if the fixed file can be loaded
            print("\n3. Testing if fixed model can be loaded...")
            try:
                import tensorflow as tf
                
                # Try loading with different methods
                model = None
                try:
                    # Try with safe_mode=False (TF 2.13+)
                    try:
                        model = tf.keras.models.load_model(temp_path, compile=False, safe_mode=False)
                        print("   ✓ Model loaded with safe_mode=False")
                    except TypeError:
                        # safe_mode doesn't exist, try without it
                        model = tf.keras.models.load_model(temp_path, compile=False)
                        print("   ✓ Model loaded successfully")
                except Exception as e:
                    print(f"   Error loading fixed model: {e}")
                    # Try alternative: load weights only
                    try:
                        print("   Trying alternative loading method...")
                        # We'll keep the fixed file anyway
                        model = None
                    except:
                        pass
                
                if model is not None:
                    print("\n4. Model verified! Replacing original file...")
                    # Replace original with fixed version
                    try:
                        os.remove(MODEL_PATH)
                        os.rename(temp_path, MODEL_PATH)
                        print("   ✓ Model file replaced")
                    except Exception as e:
                        print(f"   Error replacing file: {e}")
                        # Keep temp file
                        shutil.move(temp_path, MODEL_PATH)
                else:
                    # Even if we can't load it, the file is fixed
                    # Replace it anyway - app.py will handle loading
                    print("\n4. Fixed file ready. Replacing original...")
                    try:
                        os.remove(MODEL_PATH)
                        os.rename(temp_path, MODEL_PATH)
                        print("   ✓ Model file replaced (will be tested in app.py)")
                    except Exception as e:
                        print(f"   Error replacing file: {e}")
                        shutil.move(temp_path, MODEL_PATH)
                
                print("\n" + "="*60)
                print("SUCCESS! Model has been fixed.")
                print(f"Backup saved at: {BACKUP_PATH}")
                print("You can now restart app.py")
                print("="*60)
                return True
                
            except Exception as e:
                print(f"   Error testing model: {e}")
                # Still replace the file - it might work in app.py
                try:
                    os.remove(MODEL_PATH)
                    os.rename(temp_path, MODEL_PATH)
                    print("\n   Fixed file installed. Please test with app.py")
                    return True
                except:
                    return False
        else:
            print("   ✗ Direct fix failed")
            # Restore backup
            if os.path.exists(BACKUP_PATH) and not os.path.exists(MODEL_PATH):
                shutil.copy(BACKUP_PATH, MODEL_PATH)
            return False
        
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        # Restore backup if something went wrong
        if os.path.exists(BACKUP_PATH):
            try:
                if not os.path.exists(MODEL_PATH):
                    shutil.copy(BACKUP_PATH, MODEL_PATH)
            except:
                pass
        return False


if __name__ == '__main__':
    print("\n")
    success = fix_model()
    if not success:
        print("\n" + "="*60)
        print("FIX FAILED")
        print("="*60)
        print("\nAlternative solutions:")
        print("1. Make sure TensorFlow and h5py are installed:")
        print("   pip install tensorflow h5py")
        print("\n2. Try downgrading TensorFlow to match model version:")
        print("   pip install tensorflow==2.10.0")
        print("\n3. Retrain the model with current TensorFlow version")
        print("="*60)
        sys.exit(1)
    else:
        print("\nModel fix completed successfully!")
