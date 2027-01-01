# ❤️ CardioSense AI

### Deep Learning-Based ECG Analysis System

CardioSense AI analyzes uploaded ECG CSV signals using a Convolutional Neural Network (CNN), estimates heart rate, and plots the waveform in a Flask web interface.

---

## 🔥 Features

* 🧠 AI-based ECG Classification (Normal / Abnormal)
* ❤️ Heart Rate (BPM) Calculation using R-Peak Detection
* 📈 ECG Waveform Visualization with Peak Marking
* 🌐 Interactive Web Interface (Flask)

---

## 🛠️ Tech Stack

* Python
* TensorFlow / Keras (Deep Learning)
* Flask (Web Interface)
* Pandas, NumPy (Data Processing)
* SciPy (Signal Processing)
* Matplotlib (Visualization)
* Render (Deployment)
* GitHub (Version Control)

---

## 📂 Project Structure
~~~
CardioSense-AI/
│
├── app.py
├── config.py
├── ecg_cnn_model.h5
├── ecg_csv.py
├── ecg_plot.py
├── ecg_processing.py
├── scripts/
│   ├── check_ecg_csv.py
│   └── generate_demo_csv.py
├── tests/
├── requirements.txt
├── requirements-dev.txt
├── runtime.txt
├── render.yaml
└── README.md
~~~
---

## ⚙️ Installation (Run Locally)

```bash
git clone https://github.com/Ayushdevo/cardiosense-ai.git
cd cardiosense-ai
pip install -r requirements.txt
python app.py
```

Open in browser:
http://127.0.0.1:8000/

`PORT` overrides the default port of 8000. The model is loaded relative to
`app.py`, so startup also works when the process has a different working directory.

The selected ECG column must contain at least 400 finite numeric samples with
some variation. Missing, infinite, text, and constant samples are rejected;
removing gaps silently would change the waveform's sample timing. Use one
file per request, with the same number of fields on every row.

## Try a synthetic recording

Generate a demo without using any personal ECG data:

```bash
python scripts/generate_demo_csv.py demo.csv
python -m scripts.check_ecg_csv demo.csv
python -m scripts.check_ecg_csv demo.csv --sampling-rate 360 --json
```

The local preflight checks format, sample count and basic variation without loading the model. Pass `--json` to emit validation and summary statistics (sample count, duration, min, max, mean, standard deviation, and window variation), and `--sampling-rate` to set the sampling rate in Hz used for duration estimation. It cannot confirm recording quality or clinical validity. Upload `demo.csv` in the browser or use the API below. This waveform only
exercises the upload workflow; its model result is not clinically meaningful.

## HTTP API

Health check:

```bash
curl http://127.0.0.1:8000/api/health
```

Returns `{"status": "ok", "model_loaded": true}` when the server and model are ready.

Submit the same header-bearing CSV accepted by the form:

```bash
curl -F 'file=@demo.csv' http://127.0.0.1:8000/api/analyze
```

A successful response contains `result`, `confidence` (percent for the returned
class), `heart_rate` (BPM or null), `advice`, and `plot` (a PNG data URI).
The endpoint returns JSON errors with HTTP 400 for an invalid recording, 413
for a request over 10 MB, and 500 for an analysis failure.

## Configuration

Shared defaults live in `config.py` (`CardioSenseConfig` / `DEFAULT_CONFIG`),
including sampling rate (`360.0` Hz), sample limits (`400`–`216000`), max
upload size (`10` MB), decision threshold (`0.5`), peak detection parameters,
and plot styling. `config.load_config()` also accepts `CARDIOSENSE_*`
environment variable overrides (`CARDIOSENSE_SAMPLING_RATE_HZ`,
`CARDIOSENSE_MAX_SAMPLES`, `CARDIOSENSE_MIN_SAMPLES`,
`CARDIOSENSE_MAX_UPLOAD_BYTES`, `CARDIOSENSE_DECISION_THRESHOLD`,
`CARDIOSENSE_PEAK_DISTANCE`, `CARDIOSENSE_PEAK_HEIGHT`,
`CARDIOSENSE_PLOT_WINDOW_SAMPLES`, `CARDIOSENSE_HOST`, `PORT`,
`CARDIOSENSE_FORCE_CPU`, and `TF_CPP_MIN_LOG_LEVEL`).

## Development checks

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover model startup, signal validation, concurrent plot isolation,
probability validation, and a prediction using the checked-in CNN. Errors shown
in the interface omit internal paths and stack traces; server logs retain the
details needed to debug failures.

---

## 🚀 Deployment (Render)

1. Push code to GitHub
2. Go to Render → New Web Service
3. Connect repository
4. Set:

Build Command:

```
pip install -r requirements.txt
```

Start Command (one worker keeps a single copy of the CNN in memory):

```
gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 120 app:app
```

5. Deploy

---

## 🧠 How It Works

1. Upload ECG CSV file
2. Preprocessing:

   * Normalize signal
   * Use the first 400 normalized samples for the CNN
3. CNN Model:

   * Predict Normal / Abnormal
4. Signal Processing:

   * Detect peaks (SciPy)
   * Estimate heart rate from peak intervals across the upload, assuming 360 samples per second. Recordings at other rates produce a mis-scaled BPM estimate.
5. Output:

   * Prediction + Confidence
   * ECG waveform graph of the first 500 samples

---

## 📊 Model Details

* Model: Convolutional Neural Network (CNN)
* Input: ECG signal segment
* Output: Binary classification
* Dataset: MIT-BIH Arrhythmia Dataset

---

## ⚠️ Limitations

* Free hosting may be slow (cold start)
* High memory usage due to TensorFlow
* Not intended for medical diagnosis

---

## 👨‍💻 Author

**Ayush Tiwari**
ECE + AI | IIT Guwahati

---

## 📌 Future Improvements

* Real-time ECG monitoring
* Mobile app integration
* Lightweight model optimization
* Multi-class arrhythmia detection

---

## ⭐ Acknowledgements

* MIT-BIH ECG Database
* TensorFlow & Keras
* SciPy Signal Processing

---

## 🚀 Live Demo
👉 https://cardiosense-ai-i.onrender.com

CSV recordings are limited to 216,000 samples (10 minutes at 360 Hz), in addition to the 10 MB request limit.

CSV lead selection prefers `MLII`, then one labeled `ECG`, `signal`, or `amplitude` column. If none of those names matches, the parser uses the only named column that is not a recognized time or sample index. If several other columns remain, name the desired lead explicitly. Always include a header row.
