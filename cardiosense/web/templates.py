"""Interactive modern dashboard template (served at /dashboard, preserving legacy /)."""

from __future__ import annotations

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CardioSense AI v2 — Research Studio</title>
  <style>
    :root {
      --bg: #0b1120; --card: #111a2e; --muted: #94a3b8; --text: #e2e8f0;
      --accent: #38bdf8; --accent2: #2563eb; --border: #1e293b; --ok: #22c55e; --warn: #f59e0b; --bad: #ef4444;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 20px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
    header h1 { margin: 0; font-size: 20px; }
    .badge { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: #1e293b; color: var(--accent); }
    main { max-width: 1100px; margin: 24px auto; padding: 0 20px 40px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 18px 0; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }
    .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
    .metric { font-size: 26px; font-weight: 700; margin-top: 6px; }
    button { background: var(--accent2); color: white; border: 0; padding: 11px 18px; border-radius: 10px; cursor: pointer; font-weight: 600; }
    button:disabled { opacity: .6; cursor: wait; }
    input[type=file], select { background: #0f172a; color: var(--text); border: 1px solid var(--border); padding: 9px 12px; border-radius: 8px; }
    .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-top: 10px; }
    img { width: 100%; border-radius: 10px; margin-top: 12px; background: white; }
    pre { background: #0f172a; padding: 14px; border-radius: 10px; overflow-x: auto; font-size: 12px; color: #cbd5e1; max-height: 360px; }
    .notice { font-size: 12px; color: var(--muted); margin-top: 24px; line-height: 1.5; }
    .hidden { display: none; }
  </style>
</head>
<body>
<header>
  <h1>💓 CardioSense AI <span class="badge">v2.0 Research Studio</span></h1>
  <a href="/" style="color:#93c5fd;font-size:13px;text-decoration:none;">Classic Upload UI →</a>
</header>
<main>
  <section class="card">
    <h2 style="margin-top:0;font-size:16px;">Analyze ECG Recording (Pipeline v2)</h2>
    <div class="row">
      <input id="csvFile" type="file" accept=".csv,text/csv">
      <select id="preset">
        <option value="diagnostic">Diagnostic (0.5–40 Hz + 50 Hz notch)</option>
        <option value="diagnostic_60hz">Diagnostic (60 Hz notch)</option>
        <option value="wearable">Wearable Robust</option>
        <option value="qrs_enhance">QRS Enhance (5–15 Hz)</option>
        <option value="minimal">Minimal</option>
      </select>
      <label style="font-size:13px;"><input id="wantXai" type="checkbox" checked> XAI Overlay</label>
      <label style="font-size:13px;"><input id="wantFhir" type="checkbox" checked> FHIR R4 Bundle</label>
      <button id="runBtn">Run AI Pipeline</button>
    </div>
    <p id="status" class="label" style="margin-top:12px;">Upload a header-bearing ECG CSV to run quality gating, HRV, conformal uncertainty, XAI, and clinical reporting.</p>
  </section>

  <section id="results" class="hidden">
    <div class="grid">
      <div class="card"><div class="label">Screening Output</div><div id="mResult" class="metric">—</div></div>
      <div class="card"><div class="label">Model Score</div><div id="mConf" class="metric">—</div></div>
      <div class="card"><div class="label">Heart Rate</div><div id="mHr" class="metric">—</div></div>
      <div class="card"><div class="label">Signal Quality (SQI)</div><div id="mSqi" class="metric">—</div></div>
      <div class="card"><div class="label">Triage Tier</div><div id="mTriage" class="metric" style="font-size:18px;">—</div></div>
      <div class="card"><div class="label">Conformal Set</div><div id="mConfSet" class="metric" style="font-size:18px;">—</div></div>
    </div>
    <section class="card">
      <h3 style="margin-top:0;">Grounded Narrative & Explainability</h3>
      <p id="narrative" style="line-height:1.6;"></p>
      <img id="xaiImg" class="hidden" alt="ECG attribution overlay">
    </section>
    <section class="card" style="margin-top:14px;">
      <h3 style="margin-top:0;">Full Structured Output (HRV, Trace, Audit, FHIR)</h3>
      <pre id="rawJson"></pre>
    </section>
  </section>

  <p class="notice">
    Educational and research use only. CardioSense AI is not a medical device and cannot diagnose or exclude a heart condition.
    Conformal margins use a conservative proxy prior to cohort-specific calibration.
  </p>
</main>
<script>
const runBtn = document.getElementById('runBtn');
const statusEl = document.getElementById('status');
runBtn.addEventListener('click', async () => {
  const fileInput = document.getElementById('csvFile');
  if (!fileInput.files.length) { statusEl.textContent = 'Select a CSV file first.'; return; }
  runBtn.disabled = true; statusEl.textContent = 'Running multi-stage pipeline...';
  const fd = new FormData();
  fd.append('file', fileInput.files[0]);
  fd.append('denoise_preset', document.getElementById('preset').value);
  fd.append('include_xai', document.getElementById('wantXai').checked ? 'true' : 'false');
  fd.append('include_fhir', document.getElementById('wantFhir').checked ? 'true' : 'false');
  try {
    const res = await fetch('/api/v2/analyze', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) { statusEl.textContent = 'Error: ' + (data.error || res.status); return; }
    document.getElementById('results').classList.remove('hidden');
    document.getElementById('mResult').textContent = data.result;
    document.getElementById('mConf').textContent = data.confidence + '%';
    document.getElementById('mHr').textContent = data.heart_rate ? data.heart_rate + ' BPM' : 'N/A';
    document.getElementById('mSqi').textContent = data.signal_quality.composite_score + ' (' + data.signal_quality.grade + ')';
    document.getElementById('mTriage').textContent = data.clinical_report.triage.label;
    document.getElementById('mConfSet').textContent = '{' + data.uncertainty.conformal.prediction_set.join(', ') + '}';
    document.getElementById('narrative').textContent = data.clinical_report.narrative_summary;
    const xaiImg = document.getElementById('xaiImg');
    if (data.explainability && data.explainability.overlay_plot) {
      xaiImg.src = data.explainability.overlay_plot; xaiImg.classList.remove('hidden');
    } else { xaiImg.classList.add('hidden'); }
    document.getElementById('rawJson').textContent = JSON.stringify(data, null, 2);
    statusEl.textContent = 'Done in ' + data.total_latency_ms + ' ms.';
  } catch (err) {
    statusEl.textContent = 'Request failed: ' + err;
  } finally { runBtn.disabled = false; }
});
</script>
</body>
</html>
"""
