import json

from scripts.benchmark_models import run_benchmarks
from scripts.evaluate_conformal import evaluate_demo
from scripts.generate_model_card import main as card_main
from scripts.simulate_federated import run_simulation


def test_cli_scripts_run_cleanly(capsys):
    b = run_benchmarks(seq_len=160, patch_size=16, d_model=8, n_runs=2)
    assert len(b["benchmarks"]) == 5

    fed = run_simulation(rounds=3, clients=3, noise_multiplier=1.2)
    assert fed["rounds"] == 3 and fed["final_epsilon"] > 0.0

    conf = evaluate_demo(n_samples=200, alpha=0.10, seed=1)
    assert "empirical_coverage" in conf["evaluation"]

    assert card_main(["--format", "json"]) == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["version"] == "3.0.0"
