"""Parse a rectangular, header-bearing ECG CSV without guessing an index."""
import csv
import io
import math
from itertools import chain
from pathlib import Path

from config import DEFAULT_CONFIG

MAX_SAMPLES = DEFAULT_CONFIG.max_samples
SIGNAL_NAMES = {"ECG", "SIGNAL", "AMPLITUDE"}
INDEX_NAMES = {"TIME", "TIMESTAMP", "TIME (S)", "TIME (MS)", "TIME_S", "TIME_MS",
               "INDEX", "SAMPLE", "SAMPLES", "SAMPLE INDEX", "SAMPLE_INDEX", "SAMPLE #"}


def _numeric_label(label):
    try:
        float(label)
    except ValueError:
        return False
    return True


def _read_rows(stream):
    if not hasattr(stream, "readable"):
        stream = io.BytesIO(stream.read())
    reader = io.TextIOWrapper(stream, encoding="latin1", newline="")
    try:
        first_line = reader.readline().removeprefix("ï»¿")
        if first_line.startswith(("ÿþ\x00\x00", "\x00\x00þÿ")):
            raise ValueError("UTF-32 CSV is unsupported. Export as UTF-8 CSV.")
        if first_line.startswith(("ÿþ", "þÿ")):
            raise ValueError("UTF-16 CSV is unsupported. Export as UTF-8 CSV.")
        rows = csv.reader(chain((first_line,), reader), strict=True)
        header = next(rows, None)
        if not header:
            raise ValueError("The CSV file is empty.")
        if any("\x00" in label for label in header):
            raise ValueError("CSV headers must not contain NUL bytes.")
        labels = [label.replace("'", "").strip().upper() for label in header]
        if not any(labels):
            raise ValueError("The CSV file must have a named header.")
        if all(not label or _numeric_label(label) for label in labels):
            raise ValueError("The CSV file must have a named header, not a row of samples.")
        if labels.count("MLII") > 1:
            raise ValueError("Multiple columns match the MLII lead. Keep one ECG lead column.")
        if "MLII" in labels:
            column = labels.index("MLII")
        else:
            candidates = [i for i, label in enumerate(labels) if label in SIGNAL_NAMES]
            if len(candidates) > 1:
                raise ValueError("Multiple labeled signal columns. Keep one ECG lead column.")
            if not candidates:
                candidates = [i for i, label in enumerate(labels) if label and label not in INDEX_NAMES and not _numeric_label(label)]
                if not candidates:
                    raise ValueError("No ECG lead column found. The signal must have a named header.")
                if len(candidates) > 1:
                    raise ValueError("Name the ECG lead column MLII, ECG, signal, or amplitude.")
            column = candidates[0]
        values = []
        for row in rows:
            if len(values) >= MAX_SAMPLES:
                raise ValueError(f"CSV exceeds the {MAX_SAMPLES} sample limit.")
            if len(row) != len(labels):
                raise ValueError("Every CSV row must have the same number of fields as the header.")
            if any("\x00" in field for field in row):
                raise ValueError("CSV records must not contain NUL bytes.")
            if "_" in row[column]:
                raise ValueError("ECG samples must be numeric and finite, without missing values")
            try:
                value = float(row[column])
            except ValueError:
                raise ValueError("ECG samples must be numeric and finite, without missing values") from None
            if not math.isfinite(value):
                raise ValueError("ECG samples must be numeric and finite, without missing values")
            values.append(value)
        if not values:
            raise ValueError("The CSV file is empty.")
        return values
    except csv.Error:
        raise ValueError("Unable to read ECG CSV. Check separators and quoting.") from None
    finally:
        # Flask owns uploaded streams; closing our wrapper must not close them.
        reader.detach()


def read_samples(source):
    """Return samples from the preferred lead, accepting a path or a binary stream."""
    if isinstance(source, (str, Path)) or hasattr(source, "__fspath__"):
        with open(source, "rb") as stream:
            return _read_rows(stream)
    return _read_rows(source)
