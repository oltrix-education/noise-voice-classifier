# app.py
import streamlit as st
import numpy as np
import pandas as pd
from scipy.stats import truncnorm
from sklearn.ensemble import RandomForestClassifier
import joblib
import librosa
import tempfile
import os

st.set_page_config(page_title="Noise vs Voice", page_icon="🎧")

# ---------- Synthetic dataset generator (same logic as notebook) ----------
def tnorm(mean, sd, low, high, size):
    a, b = (low - mean) / sd, (high - mean) / sd
    return truncnorm.rvs(a, b, loc=mean, scale=sd, size=size)

def generate_synthetic_dataset(n=1200, random_state=42):
    np.random.seed(random_state)
    y = np.random.binomial(1, 0.5, size=n)

    mfcc_means = []
    for k in range(1, 14):
        if k == 1:
            mean_voice, mean_noise, sd_voice, sd_noise = -200, -100, 30, 40
        elif k in (2, 3):
            mean_voice, mean_noise, sd_voice, sd_noise = 20, 5, 6, 10
        elif k in (4, 5, 6):
            mean_voice, mean_noise, sd_voice, sd_noise = 0, 5, 6, 8
        else:
            mean_voice, mean_noise, sd_voice, sd_noise = 0, 2, 4, 6

        mfcc_means.append(np.where(y == 1,
                                   tnorm(mean_voice, sd_voice, mean_voice - 3 * sd_voice, mean_voice + 3 * sd_voice, n),
                                   tnorm(mean_noise, sd_noise, mean_noise - 3 * sd_noise, mean_noise + 3 * sd_noise, n)))
    mfcc_arr = np.vstack(mfcc_means).T

    zcr = np.where(y == 1, tnorm(0.06, 0.02, 0.01, 0.25, n), tnorm(0.12, 0.04, 0.02, 0.4, n))
    centroid = np.where(y == 1, tnorm(1600, 300, 500, 4000, n), tnorm(2600, 600, 600, 8000, n))
    bandwidth = np.where(y == 1, tnorm(1200, 300, 200, 4000, n), tnorm(2200, 600, 400, 7000, n))
    rolloff = np.where(y == 1, tnorm(2400, 400, 800, 6000, n), tnorm(3800, 800, 1000, 10000, n))
    rms = np.where(y == 1, tnorm(0.08, 0.03, 0.01, 0.3, n), tnorm(0.06, 0.03, 0.005, 0.25, n))

    cols = [*(f"mfcc{i}" for i in range(1, 14)), "zcr", "centroid", "bandwidth", "rolloff", "rms"]
    df = pd.DataFrame(np.column_stack([mfcc_arr, zcr, centroid, bandwidth, rolloff, rms]), columns=cols)
    df["target"] = y
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df

# ---------- Feature extraction for uploaded audio ----------
def extract_features_from_file(file_path, sr=22050):
    y, _ = librosa.load(file_path, sr=sr, mono=True)
    # MFCCs mean for first 13
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = mfccs.mean(axis=1)
    zcr = librosa.feature.zero_crossing_rate(y).mean()
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr).mean()
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr).mean()
    rms = librosa.feature.rms(y=y).mean()

    feature_vector = np.hstack([mfcc_means, zcr, centroid, bandwidth, rolloff, rms])
    return feature_vector

# ---------- Model loader/trainer ----------
MODEL_FILE = "audio_classifier.pkl"

@st.cache_resource
def load_or_train_model():
    # If a model file exists (for exact parity with Jupyter), load it
    if os.path.exists(MODEL_FILE):
        model = joblib.load(MODEL_FILE)
        return model, True  # loaded flag True
    # Otherwise train on synthetic data (same approach as notebook)
    df = generate_synthetic_dataset(n=1200)
    X = df.drop(columns=["target"]).values
    y = df["target"].values

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X, y)

    # save the trained model for future runs
    joblib.dump(model, MODEL_FILE)
    return model, False  # loaded flag False (we trained & saved it now)

model, loaded_flag = load_or_train_model()

# ---------- Streamlit UI ----------
st.title("Noise vs Voice — Audio Classifier 🎧")
if loaded_flag:
    st.caption("Using pre-saved model: audio_classifier.pkl")
else:
    st.caption("No pre-saved model found; trained a model from the synthetic dataset and saved it as audio_classifier.pkl")

st.write("Upload an audio file (.wav, .mp3, .ogg). The app will play it and predict **Voice** or **Noise** (model trained on synthetic data or loaded from audio_classifier.pkl).")

uploaded_file = st.file_uploader("Upload audio file", type=["wav", "mp3", "ogg"])

if uploaded_file is not None:
    # play audio
    try:
        st.audio(uploaded_file)
    except Exception:
        st.info("Audio playback may not work in this environment, but prediction will continue.")

    # save uploaded to temp file for librosa
    with tempfile.NamedTemporaryFile(delete=False, suffix="."+uploaded_file.name.split(".")[-1]) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    # extract features
    try:
        features = extract_features_from_file(tmp_path)
    except Exception as e:
        st.error(f"Feature extraction failed: {e}")
        os.unlink(tmp_path)
        raise

    # predict using model (no scaler, exactly like notebook)
    X_input = features.reshape(1, -1)
    pred = model.predict(X_input)[0]
    proba = getattr(model, "predict_proba", lambda z: None)(X_input)
    label = "Voice" if pred == 1 else "Noise"
    st.subheader(f"Prediction: {label}")
    if proba is not None:
        st.write(f"Probabilities: {proba[0].tolist()}")

    # optionally show feature vector
    if st.checkbox("Show extracted features"):
        feat_names = [*(f"mfcc{i}" for i in range(1, 14)), "zcr", "centroid", "bandwidth", "rolloff", "rms"]
        feat_df = pd.DataFrame([features], columns=feat_names).T.rename(columns={0: "value"})
        st.dataframe(feat_df)

    # cleanup
    os.unlink(tmp_path)
else:
    st.info("Upload a short audio clip to test (voice or noise).")
