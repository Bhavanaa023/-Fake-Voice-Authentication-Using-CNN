"""
Flask Server for Voice Authentication Attendance System
This server exposes a REST API endpoint for voice authentication.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import librosa
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import os
import pandas as pd
import pickle
from werkzeug.utils import secure_filename
import uuid

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend

# Constants
MODEL_PATH = 'models/vgg16_voice_auth.h5'
CLASS_INDICES_PATH = 'models/class_indices.pkl'
ATTENDANCE_FILE = 'attendance.csv'
IMG_SIZE = (224, 224)
UPLOAD_FOLDER = 'temp_uploads'
CONFIDENCE_THRESHOLD = 0.50

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model and class indices (load once at startup)
print("Loading model and class indices...")
model = None
idx_to_class = None

try:
    # Try loading with compile=False and safe_mode=False (handles version compatibility issues)
    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False, safe_mode=False)
    except TypeError:
        # safe_mode parameter might not exist in older TensorFlow versions
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    
    # If model loaded successfully, compile it with a dummy optimizer/loss
    # This is needed because we don't need training, just inference
    try:
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    except:
        # If compilation fails, that's okay - we can still use it for prediction
        print("Warning: Could not compile model, but will use it for inference anyway.")
        pass
    
    with open(CLASS_INDICES_PATH, 'rb') as f:
        class_indices = pickle.load(f)
    idx_to_class = {v: k for k, v in class_indices.items()}
    print("Model and class indices loaded successfully!")
    
except Exception as e:
    print(f"Error loading model: {e}")
    print("\nTrying alternative loading method...")
    
    # Alternative: Try loading with custom_objects to handle deprecated parameters
    try:
        import warnings
        warnings.filterwarnings('ignore')
        
        # Custom function to handle InputLayer with batch_shape
        def custom_input_layer(*args, **kwargs):
            # Remove batch_shape if present and use input_shape instead
            if 'batch_shape' in kwargs:
                batch_shape = kwargs.pop('batch_shape')
                if batch_shape and len(batch_shape) > 1:
                    kwargs['input_shape'] = batch_shape[1:]
            
            from tensorflow.keras.layers import InputLayer
            return InputLayer(*args, **kwargs)
        
        custom_objects = {'InputLayer': custom_input_layer}
        
        model = tf.keras.models.load_model(MODEL_PATH, compile=False, custom_objects=custom_objects)
        
        with open(CLASS_INDICES_PATH, 'rb') as f:
            class_indices = pickle.load(f)
        idx_to_class = {v: k for k, v in class_indices.items()}
        print("Model loaded successfully using alternative method!")
        
    except Exception as e2:
        print(f"Alternative loading also failed: {e2}")
        print("\n" + "="*60)
        print("SOLUTION: The model needs to be re-saved with current TensorFlow version.")
        print("Run this script to fix the model:")
        print("="*60)
        print("""
import tensorflow as tf
import os

MODEL_PATH = 'models/vgg16_voice_auth.h5'

try:
    # Load old model
    print("Loading old model...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    
    # Save it again with current format
    print("Re-saving model with current format...")
    model.save(MODEL_PATH, save_format='h5')
    print("Model re-saved successfully! Now restart app.py")
except Exception as e:
    print(f"Error: {e}")
""")
        print("="*60)
        model = None
        idx_to_class = None


def save_log_mel_spectrogram(audio_path, img_path):
    """Convert audio file to log-mel spectrogram image."""
    try:
        y, sr = librosa.load(audio_path, sr=16000)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        log_mel = librosa.power_to_db(mel)
        plt.figure(figsize=(2.24, 2.24))
        plt.axis('off')
        plt.tight_layout()
        plt.imshow(log_mel, origin='lower', aspect='auto', cmap='inferno')
        plt.savefig(img_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        return True
    except Exception as e:
        print(f"Error creating spectrogram: {e}")
        return False


def prepare_image(img_path):
    """Prepare image for model prediction."""
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    img = load_img(img_path, target_size=IMG_SIZE)
    img_array = img_to_array(img) / 255.0
    return np.expand_dims(img_array, axis=0)


def mark_attendance(student_name, semester, status):
    """Mark attendance in CSV file."""
    try:
        if os.path.exists(ATTENDANCE_FILE):
            df = pd.read_csv(ATTENDANCE_FILE)
        else:
            df = pd.DataFrame(columns=['Name', 'Semester', 'Status'])
        
        new_row = {'Name': student_name, 'Semester': semester, 'Status': status}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)
        print(f"Attendance recorded: {student_name}, Semester: {semester}, Status: {status}")
        return True
    except Exception as e:
        print(f"Error marking attendance: {e}")
        return False


@app.route('/authenticate', methods=['POST'])
def authenticate():
    """Authenticate voice and mark attendance."""
    try:
        # Check if model is loaded
        if model is None or idx_to_class is None:
            return jsonify({
                'error': 'Model not loaded. Please check if model files exist.',
                'status': 'Error'
            }), 500
        
        # Get form data
        if 'name' not in request.form:
            return jsonify({
                'error': 'Name is required',
                'status': 'Error'
            }), 400
        
        if 'semester' not in request.form:
            return jsonify({
                'error': 'Semester is required',
                'status': 'Error'
            }), 400
        
        if 'audio_file' not in request.files:
            return jsonify({
                'error': 'Audio file is required',
                'status': 'Error'
            }), 400
        
        student_name = request.form['name'].strip()
        semester = request.form['semester'].strip()
        audio_file = request.files['audio_file']
        
        # Validate inputs
        if not student_name or not semester:
            return jsonify({
                'error': 'Name and semester cannot be empty',
                'status': 'Error'
            }), 400
        
        # Generate unique filenames
        unique_id = str(uuid.uuid4())
        audio_filename = f'{unique_id}_audio.wav'
        img_filename = f'{unique_id}_spectrogram.png'
        audio_path = os.path.join(UPLOAD_FOLDER, audio_filename)
        img_path = os.path.join(UPLOAD_FOLDER, img_filename)
        
        try:
            # Save uploaded audio file
            audio_file.save(audio_path)
            
            # Convert audio to spectrogram
            if not save_log_mel_spectrogram(audio_path, img_path):
                return jsonify({
                    'error': 'Failed to process audio file',
                    'status': 'Error'
                }), 500
            
            # Prepare image for prediction
            x_input = prepare_image(img_path)
            
            # Predict
            preds = model.predict(x_input, verbose=0)[0]
            max_prob = np.max(preds)
            predicted_class = idx_to_class[np.argmax(preds)]
            
            # Clean up temporary files
            try:
                os.remove(audio_path)
                os.remove(img_path)
            except:
                pass
            
            # Check authentication
            is_authenticated = (
                max_prob >= CONFIDENCE_THRESHOLD and 
                predicted_class.lower() == student_name.lower()
            )
            
            # Mark attendance
            status = "Present" if is_authenticated else "Absent"
            mark_attendance(student_name, semester, status)
            
            # Prepare response
            if is_authenticated:
                return jsonify({
                    'student': predicted_class,
                    'status': status,
                    'confidence': float(max_prob),
                    'message': f'Voice authenticated successfully! {predicted_class} marked as {status}.',
                    'predicted_class': predicted_class
                }), 200
            else:
                return jsonify({
                    'student': student_name,
                    'status': status,
                    'confidence': float(max_prob),
                    'message': f'Authentication failed. Confidence: {max_prob:.2f}, Expected: {student_name}, Predicted: {predicted_class}',
                    'predicted_class': predicted_class
                }), 200
        
        except Exception as e:
            # Clean up on error
            try:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
                if os.path.exists(img_path):
                    os.remove(img_path)
            except:
                pass
            
            return jsonify({
                'error': f'Error processing authentication: {str(e)}',
                'status': 'Error'
            }), 500
    
    except Exception as e:
        return jsonify({
            'error': f'Server error: {str(e)}',
            'status': 'Error'
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    }), 200


if __name__ == '__main__':
    print("Starting Flask server...")
    print("Server will run on http://localhost:5000")
    print("Frontend should connect to: http://localhost:5000/authenticate")
    app.run(debug=True, host='0.0.0.0', port=5000)



