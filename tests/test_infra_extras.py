import numpy as np

from cardiosense.edge.onnx_spec import build_edge_manifest
from cardiosense.federated.secure_agg import secure_aggregate_masked
from cardiosense.monitoring.schema_contract import validate_recording_contract


def test_edge_manifest_secure_agg_and_contract():
    m = build_edge_manifest(model_id="cnn_mitbih_v1", input_shape=[1, 400, 1], target="cpu_int8")
    assert m["requires_recalibration_on_device"] is True

    vecs = [np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([5.0, 6.0])]
    agg = secure_aggregate_masked(vecs, seed=9)
    assert np.allclose(agg, [3.0, 4.0])

    ok = validate_recording_contract(np.zeros(500), 360.0)
    bad = validate_recording_contract(np.zeros(10), 10.0)
    assert ok["valid"] is True
    assert bad["valid"] is False and len(bad["violations"]) == 2
