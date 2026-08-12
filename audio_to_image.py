import os
import librosa
import matplotlib.pyplot as plt

DATASET_PATH = 'dataset'
IMAGE_PATH = 'dataset_images'

os.makedirs(IMAGE_PATH, exist_ok=True)

def save_log_mel_spectrogram(audio_path, img_path):
    y, sr = librosa.load(audio_path, sr=16000)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    log_mel = librosa.power_to_db(mel)
    plt.figure(figsize=(2.24, 2.24))
    plt.axis('off')
    plt.tight_layout()
    plt.imshow(log_mel, origin='lower', aspect='auto', cmap='inferno')
    plt.savefig(img_path, bbox_inches='tight', pad_inches=0)
    plt.close()

for speaker in os.listdir(DATASET_PATH):
    speaker_folder = os.path.join(DATASET_PATH, speaker)
    speaker_img_folder = os.path.join(IMAGE_PATH, speaker)
    os.makedirs(speaker_img_folder, exist_ok=True)
    for wav_file in os.listdir(speaker_folder):
        if wav_file.endswith('.wav'):
            wav_path = os.path.join(speaker_folder, wav_file)
            img_file = wav_file.replace('.wav', '.png')
            img_path = os.path.join(speaker_img_folder, img_file)
            save_log_mel_spectrogram(wav_path, img_path)
            print(f'Created {img_path}')
