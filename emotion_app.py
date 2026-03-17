import speech_recognition as sr
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import librosa
import sounddevice as sd
import os
from scipy.spatial.distance import cosine
from tensorflow.keras.models import load_model
# ===== OWNER-ONLY CONFIGURATION =====
OWNER_NAME = "harsh"          
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OWNER_VOICE_PATH = os.path.join(BASE_DIR, "voiceprints", "owner_voice.npy")
PASSPHRASE_PATH = os.path.join(BASE_DIR, "voiceprints", "passphrase.npy")

PASSPHRASE_TEXT = "my voice is my password"

# ================== LOAD EMOTION MODEL ==================
model = load_model("emotion_model.h5")


EMOTIONS = [
    "Angry",
    "Calm",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

# ================== FEATURE EXTRACTION ==================
def extract_voiceprint(audio, sr):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc = np.mean(mfcc, axis=1)   # fixed length
    return mfcc
def voice_energy(audio):
    audio = audio / (np.max(np.abs(audio)) + 1e-6)
    return np.mean(audio ** 2)


def is_speech_present(audio, threshold=0.01):
    rms = np.sqrt(np.mean(audio**2))
    return rms > threshold


def extract_emotion_features(audio, sr):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc = np.mean(mfcc, axis=1)
    mfcc = mfcc.reshape(1, 40, 1)
    return mfcc


def recognize_passphrase(audio, sr_rate):
    recognizer = sr.Recognizer()
    audio = audio / np.max(np.abs(audio))
    audio_int16 = np.int16(audio * 32767)
    audio_data = sr.AudioData(audio_int16.tobytes(), sr_rate, 2)

    try:
        text = recognizer.recognize_google(audio_data)
        print("STT TEXT:", text)
        return text.lower().strip()
    except Exception as e:
        print("STT ERROR:", e)
        return ""


def extract_passphrase_pattern(audio, sr):
    # force same duration (very important)
    target_len = sr * 3   # 3 seconds
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc = np.mean(mfcc, axis=1)   # (40,)

    # also add energy profile
    energy = np.array([np.mean(audio**2)])

    return np.concatenate([mfcc, energy])  # shape (41,)
               # temporal pattern
def enroll_passphrase(audio, sr):
    pattern = extract_passphrase_pattern(audio, sr)
    np.save(PASSPHRASE_PATH, pattern)


# ================== EMOTION PREDICTION ==================
def predict_emotion(audio, sr):
    features = extract_emotion_features(audio, sr)
    preds = model.predict(features, verbose=0)
    return EMOTIONS[np.argmax(preds)]



# ================== VOICE BIOMETRIC ==================
def enroll_voice():
    fs = 22050
    duration = 4

    os.makedirs("voiceprints", exist_ok=True)
    samples = []

    for i in range(3):
        messagebox.showinfo(
            "Enroll",
            f"Sample {i+1}/3\nSpeak:\n'{PASSPHRASE_TEXT}'"
        )

        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
        sd.wait()
        audio = recording.flatten()

        if not is_speech_present(audio):
            messagebox.showerror("Error", "No speech detected")
            return

        voiceprint = extract_voiceprint(audio, fs)
        samples.append(voiceprint)
        # 🔐 First sample se passphrase save karo
        if i == 0:
            enroll_passphrase(audio, fs)


    samples = np.array(samples)
    np.save(OWNER_VOICE_PATH, samples)

    messagebox.showinfo(
        "Success",
        "Owner enrolled with multiple voice samples"
    )


def verify_and_detect():
    print("VERIFY BUTTON CLICKED")

    print("Checking files:")
    print("Owner voice exists:", os.path.exists(OWNER_VOICE_PATH))
    print("Passphrase exists:", os.path.exists(PASSPHRASE_PATH))
    print("Owner path:", OWNER_VOICE_PATH)
    print("Passphrase path:", PASSPHRASE_PATH)

    if not os.path.exists(OWNER_VOICE_PATH) or not os.path.exists(PASSPHRASE_PATH):
        messagebox.showerror("Error", "Owner not enrolled")
        return

    fs = 22050
    duration = 4

    messagebox.showinfo(
        "Verify",
        f"Speak the passphrase:\n\n'{PASSPHRASE_TEXT}'"
    )

    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()

    audio = recording.flatten()

    if not is_speech_present(audio):
        result_label.config(text="No speech detected")
        return

    # 🔐 Voice biometric check (FIXED)

    test_voice = extract_voiceprint(audio, fs)   
    owner_voices = np.load(OWNER_VOICE_PATH)
    # 🔐 Energy consistency check
    owner_energy = np.mean([voice_energy(v) for v in owner_voices])
    test_energy = voice_energy(audio)
    if abs(test_energy - owner_energy) > 0.01:
        result_label.config(text="ACCESS DENIED\nVoice characteristics mismatch")
        return


    scores = []
    for v in owner_voices:
        scores.append(1 - cosine(test_voice, v))

    voice_similarity = np.max(scores)

    print("VOICE SIMILARITY:", voice_similarity)

    if voice_similarity < 0.90:
        result_label.config(text="ACCESS DENIED\nUnauthorized voice")
        result_label.update_idletasks()
        return




    # 🔒 Passphrase (speech-to-text) check
    spoken_text = recognize_passphrase(audio, fs)
    print("Recognized text:", spoken_text)

    if spoken_text != PASSPHRASE_TEXT:
        result_label.config(
            text=f"ACCESS DENIED\nWrong passphrase\nHeard: {spoken_text}"
        )
        return

    # 😊 Emotion detection
    emotion = predict_emotion(audio, fs)

    result_label.config(
        text=(
            f"ACCESS GRANTED\n"
            f"Owner: {OWNER_NAME}\n"
            f"Emotion: {emotion}\n"
            f"Voice Match: {voice_similarity:.2f}"
        )
    )


# ================== GUI ==================
root = tk.Tk()
root.title("Voice Biometric + Emotion Recognition")
root.geometry("460x420")
root.resizable(False, False)

tk.Label(root, text="Voice Biometric + Emotion System",
         font=("Arial", 16, "bold")).pack(pady=10)

tk.Label(root, text="Username").pack()
user_entry = tk.Entry(root, width=30)
user_entry.pack(pady=5)

tk.Button(root, text="Enroll Voice",
          width=35, command=enroll_voice).pack(pady=10)

tk.Button(root, text="Verify & Detect Emotion",
          width=35, command=verify_and_detect).pack(pady=10)

result_label = tk.Label(root, text="Result: ---",
                        font=("Arial", 13), justify="center")
result_label.pack(pady=20)

root.mainloop()
