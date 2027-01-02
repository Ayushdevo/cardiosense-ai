import numpy as np

from cardiosense.foundation.prompt_templates import format_ecg_clinical_prompt
from cardiosense.foundation.tokenizer import QuantileECGTokenizer


def test_quantile_tokenizer_and_prompt():
    sig = np.linspace(-2.0, 2.0, 200)
    tok = QuantileECGTokenizer(vocab_size=16).fit(sig)
    ids = tok.encode(sig)
    assert len(ids) == 200 and min(ids) == 0 and max(ids) == 15
    rec = tok.decode(ids)
    assert np.mean(np.abs(rec - sig)) < 0.2

    prompt = format_ecg_clinical_prompt({"result": "Normal", "confidence": 94.0, "heart_rate": 72})
    assert "not a medical diagnosis" in prompt.lower()
