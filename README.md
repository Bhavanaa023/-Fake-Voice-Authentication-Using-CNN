# Voice Authentication Attendance System

A modern, professional web-based voice authentication system for marking attendance using deep learning (VGG16).

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start the Backend Server

```bash
python app.py
```

The server will run on `http://localhost:5000`

### 3. Open the Frontend

Open `index.html` in your browser using a local server (e.g., VS Code Live Server) or simply double-click the file.

**Important:** The frontend is configured to connect to `http://localhost:5000`. If your backend runs on a different port, update the `BACKEND_URL` in `script.js`.

## 📁 Project Structure

```
.
├── app.py                 # Flask backend server
├── index.html            # Frontend HTML
├── style.css             # Custom styles
├── script.js             # Frontend JavaScript
├── requirements.txt      # Python dependencies
├── attendance_vgg16.py   # Original authentication script
├── train_vgg16.py        # Model training script
├── models/               # Trained model files
│   ├── vgg16_voice_auth.h5
│   └── class_indices.pkl
└── attendance.csv        # Attendance records
```

## 🎯 Features

- ✅ Modern, responsive UI with Tailwind CSS
- ✅ Real-time audio recording with waveform visualization
- ✅ Voice authentication using VGG16 deep learning model
- ✅ Automatic attendance marking
- ✅ Confidence score display
- ✅ Error handling and user feedback
- ✅ Mobile-friendly design

## 🎨 Frontend Features

- Beautiful gradient background
- Real-time waveform visualization during recording
- 3-second recording timer
- Loading spinner during authentication
- Success/error messages with animations
- Confidence score display

## 🔧 Backend API

### POST /authenticate

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body:
  - `name`: Student name (string)
  - `semester`: Semester (string, 1-8)
  - `audio_file`: Audio file (wav)

**Response:**
```json
{
  "student": "Keerthana",
  "status": "Present",
  "confidence": 0.91,
  "message": "Voice authenticated successfully!",
  "predicted_class": "Keerthana"
}
```

## 📝 Usage

1. Enter your name and select your semester
2. Click "Record Voice" and speak for 3 seconds
3. Click "Authenticate & Mark Attendance"
4. View the authentication result and confidence score

## 🛠️ Troubleshooting

### Microphone Access Denied
- Allow microphone access in your browser settings
- Use HTTPS or localhost (required for microphone access)

### Backend Connection Error
- Ensure the Flask server is running on port 5000
- Check if the backend URL in `script.js` matches your server

### Model Not Found
- Ensure `models/vgg16_voice_auth.h5` and `models/class_indices.pkl` exist
- Train the model first using `train_vgg16.py` if needed

## 🎓 Notes

- The system requires a trained model in the `models/` directory
- Audio files are automatically cleaned up after processing
- Attendance records are saved in `attendance.csv`
- The confidence threshold is set to 0.75 (configurable in `app.py`)

## 📄 License

This project is for educational purposes.




