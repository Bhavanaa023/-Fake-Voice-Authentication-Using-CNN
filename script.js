// Voice Authentication Attendance Studio – Frontend Logic

// Configuration
const RECORDING_DURATION = 3; // seconds
const BACKEND_URL = 'http://localhost:5000/authenticate'; // Adjust to match backend deployment

// State
let mediaRecorder = null;
let audioChunks = [];
let audioBlob = null;
let audioObjectUrl = null;
let stream = null;
let recordingTimer = null;
let timeRemaining = RECORDING_DURATION;
let isRecording = false;
let audioContext = null;
let analyser = null;
let dataArray = null;
let animationFrame = null;
let toastTimer = null;

// DOM Elements
const recordBtn = document.getElementById('recordBtn');
const recordBtnText = document.getElementById('recordBtnText');
const recordIcon = document.getElementById('recordIcon');
const reRecordBtn = document.getElementById('reRecordBtn');
const submitBtn = document.getElementById('submitBtn');
const studentNameInput = document.getElementById('studentName');
const semesterSelect = document.getElementById('semester');
const attendanceForm = document.getElementById('attendanceForm');
const timerDisplay = document.getElementById('timerDisplay');
const timer = document.getElementById('timer');
const waveformContainer = document.getElementById('waveformContainer');
const waveformCanvas = document.getElementById('waveform');
const recordingStatus = document.getElementById('recordingStatus');
const statusText = document.getElementById('statusText');
const recordingBadge = document.getElementById('recordingBadge');
const recordingSubtitle = document.getElementById('recordingSubtitle');
const audioPreviewWrapper = document.getElementById('audioPreviewWrapper');
const audioPreview = document.getElementById('audioPreview');
const previewDuration = document.getElementById('previewDuration');
const previewSize = document.getElementById('previewSize');
const loadingSpinner = document.getElementById('loadingSpinner');
const resultContainer = document.getElementById('resultContainer');
const successMessage = document.getElementById('successMessage');
const errorMessage = document.getElementById('errorMessage');
const successText = document.getElementById('successText');
const errorText = document.getElementById('errorText');
const confidenceText = document.getElementById('confidenceText');
const confidenceBar = document.getElementById('confidenceBar');
const confidenceValue = document.getElementById('confidenceValue');
const predictedLabel = document.getElementById('predictedLabel');
const resultName = document.getElementById('resultName');
const resultSemester = document.getElementById('resultSemester');
const resultStatus = document.getElementById('resultStatus');
const toast = document.getElementById('toast');
const toastMessage = document.getElementById('toastMessage');
const stepIdentity = document.getElementById('stepIdentity');
const stepVoice = document.getElementById('stepVoice');
const stepReview = document.getElementById('stepReview');

// Canvas setup
const canvasCtx = waveformCanvas.getContext('2d');
const DEFAULT_CANVAS_HEIGHT = 110;
waveformCanvas.width = waveformCanvas.offsetWidth;
waveformCanvas.height = DEFAULT_CANVAS_HEIGHT;

/* -------------------------------------------------------------
   UI Helpers
-------------------------------------------------------------- */
function setStepState(stepEl, state) {
    if (!stepEl) return;
    stepEl.dataset.state = state;
}

function updateWorkflowSteps() {
    const identityComplete = Boolean(studentNameInput.value.trim() && semesterSelect.value);
    const voiceCaptured = Boolean(audioBlob);
    const reviewVisible = !resultContainer.classList.contains('hidden');

    if (!identityComplete) {
        setStepState(stepIdentity, 'active');
        setStepState(stepVoice, 'pending');
        setStepState(stepReview, 'pending');
    } else if (!voiceCaptured) {
        setStepState(stepIdentity, 'complete');
        setStepState(stepVoice, 'active');
        setStepState(stepReview, 'pending');
    } else if (!reviewVisible) {
        setStepState(stepIdentity, 'complete');
        setStepState(stepVoice, 'complete');
        setStepState(stepReview, 'active');
    } else {
        setStepState(stepIdentity, 'complete');
        setStepState(stepVoice, 'complete');
        setStepState(stepReview, 'complete');
    }
}

function setStatus(message, variant = 'ready') {
    if (!statusText) return;
    statusText.textContent = message;
    statusText.classList.remove('is-recording', 'is-success');
    if (variant === 'recording') {
        statusText.classList.add('is-recording');
    } else if (variant === 'success') {
        statusText.classList.add('is-success');
    }
}

function setRecordingChip(message, state = 'ready') {
    if (!recordingBadge) return;
    recordingBadge.innerHTML = `<span class="badge-dot"></span>${message}`;
    recordingBadge.classList.toggle('is-recording', state === 'recording');
}

function toggleLoadingSpinner(isVisible) {
    loadingSpinner.classList.toggle('hidden', !isVisible);
}

function updateSubmitAvailability() {
    const ready = Boolean(audioBlob && studentNameInput.value.trim() && semesterSelect.value);
    submitBtn.disabled = !ready;
}

function resetRecording(preserveIdentity = true) {
    if (audioObjectUrl) {
        URL.revokeObjectURL(audioObjectUrl);
        audioObjectUrl = null;
    }
    audioBlob = null;
    audioPreviewWrapper.classList.add('hidden');
    audioPreview.pause();
    audioPreview.removeAttribute('src');
    previewDuration.textContent = `${RECORDING_DURATION}s`;
    previewSize.textContent = '-- KB';
    reRecordBtn.disabled = true;
    waveformContainer.classList.add('hidden');
    timerDisplay.classList.add('hidden');
    setStatus('Ready to capture your voice');
    setRecordingChip('Microphone ready', 'ready');
    recordingSubtitle.textContent = 'Calibrated for 3-second capture';
    drawWaveform(0);
    if (!preserveIdentity) {
        studentNameInput.value = '';
        semesterSelect.value = '';
    }
    hideResults();
    updateSubmitAvailability();
    updateWorkflowSteps();
}

function resetForm() {
    resetRecording(false);
    updateConfidenceMeter();
    predictedLabel.classList.add('hidden');
}

function hideResults() {
    resultContainer.classList.add('hidden');
    successMessage.classList.add('hidden');
    errorMessage.classList.add('hidden');
    predictedLabel.classList.add('hidden');
    confidenceText.textContent = 'Confidence score will appear here.';
    confidenceValue.textContent = '--%';
    if (confidenceBar) {
        confidenceBar.style.width = '0%';
        confidenceBar.style.background = 'linear-gradient(90deg, #22c55e, #0ea5e9, #6366f1)';
    }
    resultStatus.dataset.status = '';
    resultStatus.textContent = '--';
    resultName.textContent = '--';
    resultSemester.textContent = '--';
}

function updateConfidenceMeter(confidence) {
    if (confidence === undefined || Number.isNaN(confidence)) {
        confidenceValue.textContent = '--%';
        confidenceText.textContent = 'Confidence score will appear here.';
        if (confidenceBar) {
            confidenceBar.style.width = '0%';
            confidenceBar.style.background = 'linear-gradient(90deg, #22c55e, #0ea5e9, #6366f1)';
        }
        return;
    }

    const percent = Math.min(Math.max(confidence * 100, 0), 100);
    const formatted = percent.toFixed(1);
    confidenceValue.textContent = `${formatted}%`;
    confidenceText.textContent = `Confidence score: ${formatted}%`;

    if (confidenceBar) {
        confidenceBar.style.width = `${Math.max(percent, 6)}%`;
        if (percent >= 80) {
            confidenceBar.style.background = 'linear-gradient(90deg, #22c55e, #0ea5e9, #6366f1)';
        } else if (percent >= 60) {
            confidenceBar.style.background = 'linear-gradient(90deg, #f59e0b, #f97316)';
        } else {
            confidenceBar.style.background = 'linear-gradient(90deg, #f97316, #ef4444)';
        }
    }
}

function showToast(message, type = 'info') {
    if (!toast || !toastMessage) return;
    toastMessage.textContent = message;
    toast.classList.remove('hidden', 'toast--success', 'toast--error', 'toast--info', 'show');
    toast.classList.add(`toast--${type}`);

    requestAnimationFrame(() => {
        toast.classList.add('show');
    });

    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.classList.add('hidden'), 250);
    }, 3400);
}

/* -------------------------------------------------------------
   Recording Logic
-------------------------------------------------------------- */
async function startRecording() {
    if (isRecording) return;

    try {
        // Reset previous clip but preserve identity fields
        resetRecording(true);

        stream = await navigator.mediaDevices.getUserMedia({
            audio: {
                sampleRate: 16000,
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true
            }
        });

        audioContext = new (window.AudioContext || window.webkitAudioContext)();
        analyser = audioContext.createAnalyser();
        const source = audioContext.createMediaStreamSource(stream);
        source.connect(analyser);
        analyser.fftSize = 256;
        dataArray = new Uint8Array(analyser.frequencyBinCount);

        const options = { mimeType: 'audio/webm;codecs=opus' };
        if (!MediaRecorder.isTypeSupported(options.mimeType)) {
            options.mimeType = 'audio/webm';
            if (!MediaRecorder.isTypeSupported(options.mimeType)) {
                options.mimeType = 'audio/mp4';
            }
        }

        mediaRecorder = new MediaRecorder(stream, options);
        audioChunks = [];

        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        mediaRecorder.onstop = async () => {
            const rawBlob = new Blob(audioChunks, { type: mediaRecorder.mimeType });
            const wavBlob = await convertToWav(rawBlob);
            onRecordingReady(wavBlob);
            cleanupStream();
        };

        mediaRecorder.start();
        isRecording = true;

        recordBtn.disabled = true;
        recordBtn.classList.add('is-recording');
        recordBtnText.textContent = 'Recording...';
        recordIcon.innerHTML = '<circle cx="12" cy="12" r="6" fill="currentColor"/>';
        reRecordBtn.disabled = true;

        waveformContainer.classList.remove('hidden');
        timerDisplay.classList.remove('hidden');
        setStatus('Recording in progress — speak clearly.', 'recording');
        setRecordingChip('Listening in high fidelity', 'recording');
        recordingSubtitle.textContent = '3-second capture underway';

        timeRemaining = RECORDING_DURATION;
        timer.textContent = timeRemaining;
        recordingTimer = setInterval(() => {
            timeRemaining -= 1;
            timer.textContent = Math.max(timeRemaining, 0);
            if (timeRemaining <= 0) {
                stopRecording();
            }
        }, 1000);

        visualizeWaveform();
    } catch (error) {
        console.error('Error accessing microphone:', error);
        showToast('Microphone access denied. Please enable permissions.', 'error');
        cleanupStream();
        resetRecording(true);
    }
}

function stopRecording() {
    if (!mediaRecorder || !isRecording) return;

    mediaRecorder.stop();
    isRecording = false;

    if (recordingTimer) {
        clearInterval(recordingTimer);
        recordingTimer = null;
    }

    timerDisplay.classList.add('hidden');
    recordBtn.disabled = false;
    recordBtn.classList.remove('is-recording');
    recordBtnText.textContent = 'Record Voice';
    recordIcon.innerHTML = `
        <path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z"/>
        <path d="M17 11c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z"/>
    `;

    if (animationFrame) {
        cancelAnimationFrame(animationFrame);
    }
}

function cleanupStream() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
    if (audioContext && audioContext.state !== 'closed') {
        audioContext.close();
    }
}

async function onRecordingReady(blob) {
    audioBlob = blob;
    const sizeKB = (blob.size / 1024).toFixed(1);
    previewSize.textContent = `${sizeKB} KB`;

    // Derive duration from AudioBuffer when possible
    try {
        const arrayBuffer = await blob.arrayBuffer();
        const tempContext = new (window.AudioContext || window.webkitAudioContext)();
        const decoded = await tempContext.decodeAudioData(arrayBuffer);
        const duration = decoded.duration.toFixed(1);
        previewDuration.textContent = `${duration}s`;
        tempContext.close();
    } catch {
        previewDuration.textContent = `${RECORDING_DURATION}s`;
    }

    if (audioObjectUrl) {
        URL.revokeObjectURL(audioObjectUrl);
    }
    audioObjectUrl = URL.createObjectURL(audioBlob);
    audioPreview.src = audioObjectUrl;
    audioPreviewWrapper.classList.remove('hidden');
    reRecordBtn.disabled = false;

    setStatus('Recording locked in. Ready to authenticate.', 'success');
    setRecordingChip('Sample captured · pristine', 'ready');
    recordingSubtitle.textContent = 'You can re-record or proceed to authenticate.';

    updateSubmitAvailability();
    updateWorkflowSteps();
}

/* -------------------------------------------------------------
   Visualization
-------------------------------------------------------------- */
function visualizeWaveform() {
    if (!analyser || !isRecording) return;

    analyser.getByteFrequencyData(dataArray);
    canvasCtx.fillStyle = 'rgba(248, 250, 252, 0.95)';
    canvasCtx.fillRect(0, 0, waveformCanvas.width, waveformCanvas.height);

    const barWidth = (waveformCanvas.width / dataArray.length) * 2.3;
    let x = 0;
    const gradient = canvasCtx.createLinearGradient(0, 0, 0, waveformCanvas.height);
    gradient.addColorStop(0, '#60a5fa');
    gradient.addColorStop(0.5, '#a855f7');
    gradient.addColorStop(1, '#ec4899');
    canvasCtx.fillStyle = gradient;

    for (let i = 0; i < dataArray.length; i++) {
        const barHeight = (dataArray[i] / 255) * waveformCanvas.height;
        canvasCtx.fillRect(x, waveformCanvas.height - barHeight, barWidth, barHeight);
        x += barWidth + 1;
    }

    if (isRecording) {
        animationFrame = requestAnimationFrame(visualizeWaveform);
    }
}

function drawWaveform(amplitude = 0) {
    canvasCtx.fillStyle = 'rgba(248, 250, 252, 0.95)';
    canvasCtx.fillRect(0, 0, waveformCanvas.width, waveformCanvas.height);

    if (amplitude > 0) {
        const gradient = canvasCtx.createLinearGradient(0, 0, 0, waveformCanvas.height);
        gradient.addColorStop(0, '#60a5fa');
        gradient.addColorStop(0.5, '#a855f7');
        gradient.addColorStop(1, '#ec4899');
        canvasCtx.fillStyle = gradient;

        const barWidth = 4;
        const spacing = 3;
        let x = 0;

        while (x < waveformCanvas.width) {
            const barHeight = Math.random() * amplitude * waveformCanvas.height;
            canvasCtx.fillRect(x, waveformCanvas.height - barHeight, barWidth, barHeight);
            x += barWidth + spacing;
        }
    }
}

/* -------------------------------------------------------------
   Audio Processing Helpers
-------------------------------------------------------------- */
async function convertToWav(blob) {
    try {
        if (blob.type.includes('wav')) {
            return blob;
        }

        let context = audioContext;
        if (!context || context.state === 'closed') {
            context = new (window.AudioContext || window.webkitAudioContext)();
        }

        const arrayBuffer = await blob.arrayBuffer();
        const audioBuffer = await context.decodeAudioData(arrayBuffer);
        const wav = audioBufferToWav(audioBuffer);
        return new Blob([wav], { type: 'audio/wav' });
    } catch (error) {
        console.error('Error converting to WAV:', error);
        return new Blob([blob], { type: 'audio/wav' });
    }
}

function audioBufferToWav(buffer) {
    const length = buffer.length;
    const numberOfChannels = buffer.numberOfChannels;
    const sampleRate = buffer.sampleRate;
    const arrayBuffer = new ArrayBuffer(44 + length * numberOfChannels * 2);
    const view = new DataView(arrayBuffer);
    const channels = [];
    let offset = 0;
    let pos = 0;

    const setUint16 = (data) => {
        view.setUint16(pos, data, true);
        pos += 2;
    };
    const setUint32 = (data) => {
        view.setUint32(pos, data, true);
        pos += 4;
    };

    setUint32(0x46464952);
    setUint32(length * numberOfChannels * 2 + 36);
    setUint32(0x45564157);
    setUint32(0x20746d66);
    setUint32(16);
    setUint16(1);
    setUint16(numberOfChannels);
    setUint32(sampleRate);
    setUint32(sampleRate * numberOfChannels * 2);
    setUint16(numberOfChannels * 2);
    setUint16(16);
    setUint32(0x61746164);
    setUint32(length * numberOfChannels * 2);

    for (let i = 0; i < numberOfChannels; i++) {
        channels.push(buffer.getChannelData(i));
    }

    while (pos < arrayBuffer.byteLength) {
        for (let i = 0; i < numberOfChannels; i++) {
            let sample = Math.max(-1, Math.min(1, channels[i][offset]));
            sample = sample < 0 ? sample * 0x8000 : sample * 0x7FFF;
            view.setInt16(pos, sample, true);
            pos += 2;
        }
        offset++;
    }

    return arrayBuffer;
}

/* -------------------------------------------------------------
   Form Submission & Result Handling
-------------------------------------------------------------- */
async function handleSubmit(event) {
    event.preventDefault();

    const name = studentNameInput.value.trim();
    const semester = semesterSelect.value;

    if (!name || !semester) {
        showToast('Please fill in both name and semester.', 'error');
        return;
    }

    if (!audioBlob) {
        showToast('Please record your voice before authenticating.', 'error');
        return;
    }

    hideResults();
    toggleLoadingSpinner(true);
    submitBtn.disabled = true;

    try {
        const formData = new FormData();
        formData.append('name', name);
        formData.append('semester', semester);
        formData.append('audio_file', audioBlob, 'recording.wav');

        const response = await fetch(BACKEND_URL, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(`HTTP error: ${response.status}`);
        }

        const data = await response.json();
        toggleLoadingSpinner(false);
        submitBtn.disabled = false;

        if (data.status === 'Present' || data.message?.toLowerCase().includes('success')) {
            showSuccess(data, name, semester);
        } else {
            showError(data, name, semester);
        }
    } catch (error) {
        console.error('Error submitting form:', error);
        toggleLoadingSpinner(false);
        submitBtn.disabled = false;
        showToast('Unable to reach the server. Ensure the backend is running.', 'error');
    }
}

function showSuccess(data, fallbackName, semester) {
    const displayName = data.student || fallbackName;
    const displaySemester = semesterSelect.options[semesterSelect.selectedIndex]?.text || `Semester ${semester}`;
    const status = data.status || 'Present';

    resultContainer.classList.remove('hidden');
    successMessage.classList.remove('hidden');
    errorMessage.classList.add('hidden');

    successText.textContent = data.message || `${displayName} authenticated successfully and marked ${status}.`;
    resultName.textContent = displayName;
    resultSemester.textContent = displaySemester;
    resultStatus.dataset.status = status;
    resultStatus.textContent = status;
    updateConfidenceMeter(data.confidence);

    if (data.predicted_class) {
        predictedLabel.textContent = `Predicted as — ${data.predicted_class}`;
        predictedLabel.classList.remove('hidden');
    } else {
        predictedLabel.classList.add('hidden');
    }

    showToast(`Attendance marked for ${displayName}.`, 'success');
    updateWorkflowSteps();
}

function showError(data, fallbackName, semester) {
    const message = data?.message || 'Authentication failed or name mismatch.';
    const confidence = data?.confidence;
    const predicted = data?.predicted_class;
    const displayName = fallbackName || studentNameInput.value.trim() || '--';
    const displaySemester = semesterSelect.options[semesterSelect.selectedIndex]?.text || (semester ? `Semester ${semester}` : '--');

    resultContainer.classList.remove('hidden');
    errorMessage.classList.remove('hidden');
    successMessage.classList.add('hidden');

    errorText.textContent = message;
    resultName.textContent = displayName;
    resultSemester.textContent = displaySemester;

    const status = data?.status || 'Absent';
    resultStatus.dataset.status = status;
    resultStatus.textContent = status;

    updateConfidenceMeter(confidence);

    if (predicted) {
        predictedLabel.textContent = `Predicted as — ${predicted}`;
        predictedLabel.classList.remove('hidden');
    } else {
        predictedLabel.classList.add('hidden');
    }

    showToast(message, 'error');
    updateWorkflowSteps();
}

/* -------------------------------------------------------------
   Event Listeners & Initialization
-------------------------------------------------------------- */
recordBtn.addEventListener('click', () => {
    if (isRecording) {
        stopRecording();
    } else {
        startRecording();
    }
});

reRecordBtn.addEventListener('click', () => {
    if (isRecording) return;
    startRecording();
});

attendanceForm.addEventListener('submit', handleSubmit);

studentNameInput.addEventListener('input', () => {
    updateSubmitAvailability();
    updateWorkflowSteps();
});

semesterSelect.addEventListener('change', () => {
    updateSubmitAvailability();
    updateWorkflowSteps();
});

window.addEventListener('resize', () => {
    waveformCanvas.width = waveformCanvas.offsetWidth;
    if (!isRecording) {
        drawWaveform(audioBlob ? 0.6 : 0);
    }
});

if (toast) {
    toast.addEventListener('click', () => {
        toast.classList.remove('show');
        setTimeout(() => toast.classList.add('hidden'), 200);
    });
}

if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showToast('Your browser does not support audio recording. Please use Chrome, Edge, or Firefox.', 'error');
    recordBtn.disabled = true;
}

window.addEventListener('beforeunload', () => {
    if (audioObjectUrl) {
        URL.revokeObjectURL(audioObjectUrl);
    }
});

// Initial state
drawWaveform(0.4);
resetRecording(true);
updateWorkflowSteps();














