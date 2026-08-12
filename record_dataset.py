# record_dataset.py
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import os
import re

def record_voice(student_name, samples=3, duration=3, fs=16000):
    # Create folder for student if it doesn't exist
    student_folder = f'dataset/{student_name}'
    os.makedirs(student_folder, exist_ok=True)

    # Check existing recordings and find the next sample number
    existing_files = [f for f in os.listdir(student_folder) if f.endswith('.wav')]
    existing_nums = []

    # Extract sample numbers from existing filenames
    for f in existing_files:
        match = re.search(r'_sample_(\d+)\.wav', f)
        if match:
            existing_nums.append(int(match.group(1)))

    # Determine next starting number
    next_num = max(existing_nums, default=0) + 1

    # Record new samples
    for i in range(samples):
        sample_num = next_num + i
        print(f'Recording sample {sample_num} for {student_name}...')
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
        sd.wait()
        filename = f'{student_folder}/{student_name}_sample_{sample_num}.wav'
        wav.write(filename, fs, recording)
        print(f'Saved {filename}')

if __name__ == "__main__":
    student_name = input("Enter student's name: ").strip()
    record_voice(student_name)
