"""
Simple Model Fix - Directly patches H5 file without loading model
"""

import os
import json
import shutil

MODEL_PATH = 'models/vgg16_voice_auth.h5'
BACKUP_PATH = 'models/vgg16_voice_auth_backup.h5'

def fix_model_direct():
    """Fix the model by directly patching the H5 file."""
    print("="*60)
    print("Simple Model Fix - Direct H5 File Patch")
    print("="*60)
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}")
        return False
    
    # Check h5py
    try:
        import h5py
        print(f"[OK] h5py available")
    except ImportError:
        print("[ERROR] h5py not installed. Installing...")
        os.system("pip install h5py")
        try:
            import h5py
            print("[OK] h5py installed")
        except:
            print("[ERROR] Failed to install h5py. Please run: pip install h5py")
            return False
    
    # Create backup
    print(f"\n1. Creating backup...")
    if os.path.exists(BACKUP_PATH):
        try:
            os.remove(BACKUP_PATH)
        except:
            pass
    
    try:
        shutil.copy(MODEL_PATH, BACKUP_PATH)
        print(f"[OK] Backup created: {BACKUP_PATH}")
    except Exception as e:
        print(f"[ERROR] Error creating backup: {e}")
        return False
    
    # Fix the model file
    print("\n2. Fixing model file...")
    temp_path = MODEL_PATH + '.fixed'
    
    try:
        import h5py
        
        # Step 1: Copy the entire file first (preserves all structure)
        print("   Copying model file...")
        shutil.copy(MODEL_PATH, temp_path)
        print("   [OK] File copied")
        
        # Step 2: Open in read-write mode and fix just the config
        print("   Fixing model config...")
        with h5py.File(temp_path, 'r+') as f:
            if 'model_config' in f.attrs:
                config_str = f.attrs['model_config']
                
                # Decode if bytes
                if isinstance(config_str, bytes):
                    config_str = config_str.decode('utf-8')
                
                # Parse JSON
                try:
                    config = json.loads(config_str)
                except json.JSONDecodeError as e:
                    print(f"   [ERROR] Error parsing JSON: {e}")
                    return False
                
                # Recursively fix layers
                changes_made = 0
                
                def fix_layers(layer):
                    nonlocal changes_made
                    if isinstance(layer, dict):
                        if 'config' in layer:
                            layer_config = layer['config']
                            if 'batch_shape' in layer_config:
                                # Convert batch_shape to input_shape
                                batch_shape = layer_config['batch_shape']
                                if batch_shape and isinstance(batch_shape, list) and len(batch_shape) > 1:
                                    layer_config['input_shape'] = batch_shape[1:]
                                del layer_config['batch_shape']
                                changes_made += 1
                        
                        # Recursively process nested layers
                        if 'layers' in layer:
                            for sublayer in layer['layers']:
                                fix_layers(sublayer)
                
                fix_layers(config)
                
                if changes_made > 0:
                    print(f"   [OK] Fixed {changes_made} layer(s)")
                else:
                    print("   [INFO] No batch_shape issues found")
                
                # Save fixed config back
                f.attrs['model_config'] = json.dumps(config).encode('utf-8')
                print("   [OK] Model config updated")
            else:
                print("   [INFO] No model_config found (may use SavedModel format)")
                print("   [WARN] Cannot fix - model may need to be reloaded and re-saved")
                return False
        
        # Replace original with fixed version
        print("\n3. Installing fixed model...")
        try:
            os.remove(MODEL_PATH)
            os.rename(temp_path, MODEL_PATH)
            print("[OK] Model fixed and installed!")
        except Exception as e:
            print(f"[ERROR] Error replacing file: {e}")
            # Try alternative
            try:
                shutil.move(temp_path, MODEL_PATH)
                print("[OK] Model fixed and installed (using alternative method)!")
            except:
                print("[ERROR] Failed to install fixed model")
                return False
        
        print("\n" + "="*60)
        print("SUCCESS! Model has been fixed.")
        print(f"Backup: {BACKUP_PATH}")
        print("You can now restart app.py")
        print("="*60)
        return True
        
    except Exception as e:
        print(f"\n[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()
        
        # Restore backup if fix failed
        if os.path.exists(BACKUP_PATH):
            try:
                if not os.path.exists(MODEL_PATH) or os.path.exists(temp_path):
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    if not os.path.exists(MODEL_PATH):
                        shutil.copy(BACKUP_PATH, MODEL_PATH)
                    print("\n[OK] Original model restored from backup")
            except:
                pass
        
        return False


if __name__ == '__main__':
    print("\n")
    success = fix_model_direct()
    if not success:
        print("\n" + "="*60)
        print("FIX FAILED")
        print("="*60)
        print("\nPlease try:")
        print("1. Install h5py: pip install h5py")
        print("2. Check if model file exists: models/vgg16_voice_auth.h5")
        print("3. Run diagnostics: python check_environment.py")
        print("="*60)
        exit(1)
    else:
        print("\n[OK] Fix completed successfully!")

