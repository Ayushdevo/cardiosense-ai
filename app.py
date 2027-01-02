
import os
import io
import base64
import logging
from pathlib import Path

import numpy as np

from flask import Flask, request, jsonify, render_template_string
from scipy.signal import find_peaks
from PIL import Image

from config import DEFAULT_CONFIG
from ecg_csv import read_samples
from ecg_processing import binary_probability, prepare_signal
from ecg_plot import render_ecg_plot

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", DEFAULT_CONFIG.tf_cpp_min_log_level)

import tensorflow as tf

if DEFAULT_CONFIG.force_cpu:
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        logger.warning("TensorFlow devices were already initialized.")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ecg_cnn_model.h5"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"ECG model not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    compile=False
)

# Required by Flask/Vercel.
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = DEFAULT_CONFIG.max_upload_bytes

from cardiosense.web import DASHBOARD_HTML, create_api_v2_blueprint, create_api_v3_blueprint

app.register_blueprint(
    create_api_v2_blueprint(
        predict_fn=lambda batch: model.predict(batch, verbose=0),
        window_length=model.input_shape[1],
        sampling_rate_hz=DEFAULT_CONFIG.sampling_rate_hz,
        decision_threshold=DEFAULT_CONFIG.decision_threshold,
    )
)
app.register_blueprint(
    create_api_v3_blueprint(
        predict_fn=lambda batch: model.predict(batch, verbose=0),
        window_length=model.input_shape[1],
        sampling_rate_hz=DEFAULT_CONFIG.sampling_rate_hz,
        decision_threshold=DEFAULT_CONFIG.decision_threshold,
    )
)


@app.get("/dashboard")
def dashboard():
    """Serve the modern CardioSense AI v2 interactive research studio UI."""
    return render_template_string(DASHBOARD_HTML)


# --------------------------------------------------
# PREPROCESS ECG
# --------------------------------------------------

def preprocess(filepath):
    try:
        return prepare_signal(read_samples(filepath), model.input_shape[1]), None
    except (OSError, UnicodeError) as exc:
        logger.warning("Unable to read ECG CSV: %s", exc)
        return None, "Unable to read ECG CSV."
    except (ValueError, TypeError) as exc:
        logger.warning("Invalid ECG data: %s", exc)
        return None, str(exc)

    except Exception:
        logger.exception("Unable to preprocess ECG")
        return None, "Unable to read or preprocess this CSV file."


# --------------------------------------------------
# IMAGE CONVERSION
# --------------------------------------------------

def image_to_data_uri(result):
    """Convert common plot return types into a browser image."""
    if result is None:
        return None

    if isinstance(result, (str, os.PathLike)):
        path = Path(result)
        if not path.is_file():
            raise ValueError("ECG plot file does not exist.")
        result = path.read_bytes()

    buffer = io.BytesIO()

    if isinstance(result, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(result)) as source:
            source.convert("RGBA").save(buffer, format="PNG")
        raw = buffer.getvalue()
    elif hasattr(result, "savefig"):
        result.savefig(buffer, format="png", bbox_inches="tight")
        raw = buffer.getvalue()
    elif isinstance(result, Image.Image):
        result.convert("RGBA").save(buffer, format="PNG")
        raw = buffer.getvalue()
    elif hasattr(result, "save"):
        result.save(buffer, format="PNG")
        raw = buffer.getvalue()
    else:
        if np.ma.is_masked(result):
            raise ValueError("ECG plot pixels must not be masked.")
        array = np.asarray(result)

        if array.ndim not in (2, 3) or array.size == 0:
            raise ValueError("Unsupported ECG plot format.")
        if array.ndim == 3 and array.shape[2] not in (2, 3, 4):
            raise ValueError("Unsupported ECG plot format.")

        if np.iscomplexobj(array) or not np.issubdtype(array.dtype, np.number):
            raise ValueError("ECG plot pixels must be real numeric values.")
        if not np.isfinite(array).all():
            raise ValueError("ECG plot pixels must be finite.")
        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating):
                if array.size and array.min() >= 0 and array.max() <= 1:
                    array = array * 255
            array = np.clip(array, 0, 255).astype(np.uint8)

        raw_image = Image.fromarray(array)
        raw_image.save(buffer, format="PNG")
        raw = buffer.getvalue()

    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{encoded}"


# --------------------------------------------------
# ECG ANALYSIS
# --------------------------------------------------


def _analyze_ecg(filepath):
    result_data, error = preprocess(filepath)

    if result_data is None:
        raise ValueError(error or "Invalid ECG file.")

    segment, signal = result_data

    try:
        prediction = binary_probability(model.predict(segment, verbose=0))
    except ValueError as exc:
        raise RuntimeError("The ECG model could not produce a valid prediction") from exc

    threshold = DEFAULT_CONFIG.decision_threshold
    result = "Abnormal" if prediction > threshold else "Normal"
    confidence = (
        prediction * 100
        if prediction > threshold
        else (1 - prediction) * 100
    )

    signal = np.asarray(signal).reshape(-1)
    peaks, _ = find_peaks(
        signal,
        distance=DEFAULT_CONFIG.peak_distance,
        height=DEFAULT_CONFIG.peak_height,
    )

    heart_rate = None
    if len(peaks) > 1:
        mean_rr = float(np.mean(np.diff(peaks))) / DEFAULT_CONFIG.sampling_rate_hz
        if mean_rr > 0:
            heart_rate = int(round(60 / mean_rr))

    try:
        plot = render_ecg_plot(signal, peaks, heart_rate)
    except ValueError as exc:
        raise RuntimeError("ECG plot rendering failed") from exc

    analysis = {
        "result": result,
        "confidence": round(confidence, 2),
        "heart_rate": heart_rate,
        "advice": (
            "Please consult a qualified healthcare professional."
            if result == "Abnormal"
            else "This result does not rule out a heart condition."
        ),
    }
    return analysis, plot


def analyze_ecg(filepath):
    analysis, plot = _analyze_ecg(filepath)
    return {**analysis, "plot": image_to_data_uri(plot)}


def predict_ecg(filepath):
    """Return the legacy display text and detached ECG plot."""
    if not isinstance(filepath, (str, os.PathLike)):
        return "Please select an ECG CSV file.", None
    try:
        analysis, plot = _analyze_ecg(filepath)
    except ValueError as exc:
        return str(exc), None
    except Exception:
        logger.exception("ECG analysis failed")
        return "ECG analysis failed. Please try again.", None
    return (
        f"Result: **{analysis['result']}**\n\nConfidence: {analysis['confidence']:.2f}%"
        f"\n\n{analysis['advice']}",
        plot,
    )


# --------------------------------------------------
# WEB UI
# --------------------------------------------------

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CardioSense AI</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 28px 16px; min-height: 100vh;
      font-family: system-ui, sans-serif; color: #172033;
      background: linear-gradient(135deg, #eef5ff, #f8faff);
    }
    main {
      max-width: 760px; margin: auto; padding: 28px;
      background: white; border-radius: 20px;
      box-shadow: 0 12px 40px #20305015;
    }
    h1 { margin-top: 0; color: #173e75; }
    .muted { color: #637087; line-height: 1.6; }
    form { margin: 24px 0; }
    input[type=file] {
      width: 100%; padding: 16px; border: 1px dashed #8da8cc;
      border-radius: 12px; background: #f8fbff;
    }
    button {
      margin-top: 14px; padding: 13px 20px; border: 0;
      border-radius: 10px; background: #2459c4; color: white;
      font-weight: 650; cursor: pointer; width: 100%;
    }
    button:disabled { opacity: .6; cursor: wait; }
    .result {
      margin-top: 22px; padding: 18px; border-radius: 12px;
      background: #f4f7fb; overflow-wrap: anywhere;
    }
    img { width: 100%; height: auto; margin-top: 18px; border-radius: 10px; }
    .error { color: #a12626; }
    footer { font-size: 13px; margin-top: 24px; }
  </style>
</head>
<body>
<main>
  <h1>💓 CardioSense AI</h1>
  <p class="muted">
    Upload an ECG CSV file to run an experimental model analysis.
    The file must contain numeric ECG samples.
  </p>

  <form action="{{ url_for('analyze') }}" method="post" enctype="multipart/form-data">
    <label for="ecg-file">ECG recording (CSV)</label>
    <p id="upload-help">Choose a CSV with a header and at least {{ model_samples }} numeric samples. Maximum request size: {{ max_upload_mb }} MB.</p>
    <input id="ecg-file" aria-describedby="upload-help" type="file" name="file" accept=".csv,text/csv" required>
    <button type="submit">🔍 Analyze ECG</button>
  </form>

  {% if error %}
    <div class="result error" role="alert"><strong>Analysis failed:</strong> {{ error }}</div>
  {% endif %}

  {% if result %}
    <section class="result" aria-labelledby="analysis-heading">
      <h2 id="analysis-heading">{{ result.result }}</h2>
      <p><strong>Model score:</strong> {{ result.confidence }}%</p>
      <p><strong>Estimated heart rate:</strong>
        {% if result.heart_rate is none %}Unavailable{% else %}{{ result.heart_rate }} BPM{% endif %}
      </p>
      <p>{{ result.advice }}</p>
      {% if result.plot %}
        <img src="{{ result.plot }}" alt="Plot of the first {{ plot_window_samples }} ECG samples or fewer if the recording is shorter">
      {% endif %}
    </section>
  {% endif %}

  <footer class="muted">
    Educational use only. This tool is not a medical device and cannot
    diagnose or exclude a heart condition. Seek professional medical care
    for symptoms or concerns.
  </footer>
</main>
</body>
</html>
"""


@app.after_request
def protect_analysis_response(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    if request.path in ("/analyze", "/api/analyze"):
        response.cache_control.no_store = True
    return response


@app.context_processor
def upload_requirements():
    return {
        "model_samples": model.input_shape[1],
        "max_upload_mb": f"{DEFAULT_CONFIG.max_upload_mb:g}",
        "plot_window_samples": DEFAULT_CONFIG.plot_window_samples,
    }


@app.get("/")
def home():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


def single_csv_upload(missing_message):
    uploaded = request.files.getlist("file")
    if len(uploaded) > 1:
        return None, "Upload one ECG recording at a time."
    uploaded = next(iter(uploaded), None)

    if uploaded is None or not uploaded.filename:
        return None, missing_message

    if Path(uploaded.filename).suffix.lower() != ".csv":
        return None, "Only CSV files are accepted."
    return uploaded, None


@app.post("/analyze")
def analyze():
    uploaded, error = single_csv_upload("Please select a CSV file.")
    if error:
        return render_template_string(PAGE, error=error), 400

    try:
        result = analyze_ecg(uploaded.stream)
        return render_template_string(PAGE, result=result)

    except ValueError as exc:
        return render_template_string(PAGE, error=str(exc)), 400

    except Exception:
        logger.exception("ECG analysis request failed")
        return render_template_string(
            PAGE,
            error="Analysis failed. Check the CSV format and server logs."
        ), 500


@app.post("/api/analyze")
def analyze_api():
    """JSON API endpoint for clients that submit multipart form data."""
    uploaded, error = single_csv_upload("No CSV file uploaded.")
    if error:
        return jsonify({"error": error}), 400

    try:
        result = analyze_ecg(uploaded.stream)
        return jsonify(result)

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    except Exception:
        logger.exception("ECG API request failed")
        return jsonify({"error": "ECG analysis failed."}), 500


@app.errorhandler(400)
def malformed_request(_error):
    message = "Malformed upload request. Send one CSV as multipart form data."
    if request.path == "/api/analyze":
        return jsonify({"error": message}), 400
    return render_template_string(PAGE, error=message), 400


@app.errorhandler(413)
def file_too_large(_error):
    message = f"File exceeds the {DEFAULT_CONFIG.max_upload_mb:g} MB upload limit."
    if request.path == "/analyze":
        return render_template_string(PAGE, error=message), 413
    return jsonify({"error": message}), 413


# Local development only. Vercel imports `app` directly.
if __name__ == "__main__":
    app.run(
        host=DEFAULT_CONFIG.default_host,
        port=DEFAULT_CONFIG.default_port,
        debug=False
    )
