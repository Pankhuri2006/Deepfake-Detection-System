import streamlit as st
import cv2
import numpy as np
import tempfile
from tensorflow.keras.models import load_model
from PIL import Image
import librosa
import tempfile
from pydub import AudioSegment
import numpy as np
import os

# Load model
model = load_model("deepfake_model.keras")

# Function for video prediction
def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)
    
    predictions = []
    count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if count % 10 == 0:
            frame = cv2.resize(frame, (128,128))
            frame = frame / 255.0
            frame = np.expand_dims(frame, axis=0)
            
            pred = model.predict(frame)[0][0]
            predictions.append(pred)
        
        count += 1
        
        if len(predictions)==30:
            break
    
    cap.release()
    
    if len(predictions) == 0:
        return "Error processing video"
    
    avg = sum(predictions) / len(predictions)
    
    if avg > 0.5:
        return f"FAKE VIDEO ({round(avg*100,2)}%)"
    else:
        return f"REAL VIDEO ({round((1-avg)*100,2)}%)"
def predict_audio(file_path):
    
    try:
        # 🔥 HANDLE MP4 (extract audio)
        if file_path.endswith(".mp4"):
            new_path = file_path.replace(".mp4", ".wav")
            os.system(f'ffmpeg -i "{file_path}" -vn "{new_path}" -y')
            file_path = new_path
        
        # Load audio
        y, sr = librosa.load(file_path)
        
        # Take first 3 sec
        max_samples = sr * 3
        if len(y) > max_samples:
            y = y[:max_samples]
        
    except Exception as e:
        return f"Error loading audio: {e}"
    
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc = np.mean(mfcc.T, axis=0)
    
    mfcc = np.expand_dims(mfcc, axis=0)
    
    pred = audio_model.predict(mfcc)[0][0]
    
    if pred > 0.5:
        return "FAKE AUDIO"
    else:
        return "REAL AUDIO"
# UI
st.title("Deepfake Detection System")

option = st.selectbox("Choose Detection Type", ["Image", "Video", "Audio"])


# IMAGE
if option == "Image":
    uploaded_file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])
    
    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img)
        
        img = img.resize((128,128))
        img = np.array(img) / 255.0
        img = np.expand_dims(img, axis=0)
        
        pred = model.predict(img)[0][0]
        
        if pred > 0.5:
            st.error("FAKE IMAGE")
        else:
            st.success("REAL IMAGE")


# VIDEO
if option == "Video":
    video_file = st.file_uploader("Upload Video", type=["mp4"])
    
    if video_file is not None:
        
        # 🎥 SHOW VIDEO (ADD THIS)
        st.video(video_file)
        
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(video_file.read())
            tmp_path = tmp.name
        
        st.write("Analyzing video...")
        
        result = predict_video(tmp_path)
        
        st.write(result)
audio_model = load_model("audio_model.keras")
if option == "Audio":
    audio_file = st.file_uploader("Upload Audio", type=["wav","mp3"])
    
    if audio_file is not None:
        st.audio(audio_file)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tmp.write(audio_file.read())
            tmp_path = tmp.name
        
        result = predict_audio(tmp_path)
        
        st.write(result)
#py -m streamlit run app.py