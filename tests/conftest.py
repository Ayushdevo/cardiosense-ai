import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

# config.DEFAULT_CONFIG reads the environment when it is first imported, so
# settings from the developer's shell must be dropped before that happens.
for name in list(os.environ):
    if name.startswith("CARDIOSENSE_") or name in {"PORT", "TF_CPP_MIN_LOG_LEVEL"}:
        del os.environ[name]
