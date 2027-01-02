# REST API v2 Reference

All v2 routes live under `/api/v2` and leave legacy endpoints (`/`, `/analyze`, `/api/analyze`, `/api/health`) completely unchanged.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/v2/capabilities` | Returns version, window length, feature list, and safety disclaimer |
| `GET` | `/api/v2/models` | Lists registered production CNN and next-gen reference architectures |
| `GET` | `/api/v2/model-card` | Returns structured Model Card transparency metadata |
| `GET` | `/api/v2/metrics` | Returns live telemetry ring-buffer snapshot and operational alerts |
| `POST` | `/api/v2/quality` | Fast Signal Quality Index (SQI) assessment without running TensorFlow |
| `POST` | `/api/v2/analyze` | Runs full pipeline (`denoise_preset`, `include_xai`, `include_fhir`, `sampling_rate_hz`) |
| `POST` | `/api/v2/fhir` | Exports HL7 FHIR R4 Bundle (`Observation` + `DiagnosticReport`) |
| `GET` | `/dashboard` | Serves the modern interactive CardioSense AI v2 Research Studio UI |

### Example
```bash
curl -F 'file=@demo.csv' -F 'denoise_preset=diagnostic' -F 'include_xai=true' -F 'include_fhir=true' \
  http://127.0.0.1:8000/api/v2/analyze
```
