import examples.conformal_safety_gate as ex_conf
import examples.federated_privacy_demo as ex_fed
import examples.foundation_clip_fewshot as ex_clip
import examples.multilead_analysis as ex_ml
import examples.quickstart_pipeline as ex_pipe
import examples.ssm_vs_transformer_scaling as ex_scale


def test_all_examples_execute_cleanly(capsys):
    for mod in (ex_pipe, ex_scale, ex_clip, ex_ml, ex_conf, ex_fed):
        mod.main()
    out = capsys.readouterr().out
    assert "Triage:" in out
    assert "InfoNCE loss" in out
    assert "FedAvg round" in out
