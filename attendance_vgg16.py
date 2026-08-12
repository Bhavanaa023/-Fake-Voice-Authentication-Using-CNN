import tensorflow as tf
import sounddevice as sd
import scipy.io.wavfile as wav
import librosa
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import pickle

# Constants: update paths if your folder structure is different
MODEL_PATH = 'models/vgg16_voice_auth.h5'
CLASS_INDICES_PATH = 'models/class_indices.pkl'
ATTENDANCE_FILE = 'attendance.csv'
IMG_SIZE = (224, 224)

def record_sample(duration=2, fs=16000):
    print("Please speak now...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()
    filename = 'temp.wav'
    wav.write(filename, fs, recording)
    return filename

def save_log_mel_spectrogram(audio_path):
    y, sr = librosa.load(audio_path, sr=16000)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    log_mel = librosa.power_to_db(mel)
    plt.figure(figsize=(2.24, 2.24))
    plt.axis('off')
    plt.tight_layout()
    plt.imshow(log_mel, origin='lower', aspect='auto', cmap='inferno')
    img_path = 'temp.png'
    plt.savefig(img_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    return img_path

def prepare_image(img_path):
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    img = load_img(img_path, target_size=IMG_SIZE)
    img_array = img_to_array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

def mark_attendance(student_name, semester, status):
    if os.path.exists(ATTENDANCE_FILE):
        df = pd.read_csv(ATTENDANCE_FILE)
    else:
        df = pd.DataFrame(columns=['Name', 'Semester', 'Status'])
    
    new_row = {'Name': student_name, 'Semester': semester, 'Status': status}
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(ATTENDANCE_FILE, index=False)
    print(f"Attendance recorded: {student_name}, Semester: {semester}, Status: {status}")

def authenticate_and_mark():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_INDICES_PATH, 'rb') as f:
        class_indices = pickle.load(f)
    idx_to_class = {v: k for k, v in class_indices.items()}

    student_name = input("Enter student name: ").strip()
    semester = input("Enter semester: ").strip()

    sample_wav = record_sample()
    sample_img = save_log_mel_spectrogram(sample_wav)
    x_input = prepare_image(sample_img)

    preds = model.predict(x_input)[0]
    max_prob = np.max(preds)
    predicted_class = idx_to_class[np.argmax(preds)]

    os.remove(sample_wav)
    os.remove(sample_img)

    CONFIDENCE_THRESHOLD = 0.50
    if max_prob >= CONFIDENCE_THRESHOLD and predicted_class.lower() == student_name.lower():
        print(f"Voice authenticated as {predicted_class} with confidence {max_prob:.2f}")
        mark_attendance(student_name, semester, "Present")
    else:
        print("Authentication failed or name mismatch. Marking as Absent.")
        mark_attendance(student_name, semester, "Absent")

if __name__ == "__main__":
    authenticate_and_mark()
