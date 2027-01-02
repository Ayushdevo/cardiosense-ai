.PHONY: test demo lint card bench conformal federated serve

test:
	python -m pytest -q

demo:
	python scripts/generate_demo_csv.py demo.csv
	python -m scripts.analyze_ecg_cli demo.csv --no-model --include-xai --include-fhir

card:
	python -m scripts.generate_model_card --format markdown --out MODEL_CARD.md

bench:
	python -m scripts.benchmark_models --seq-len 400 --runs 5

conformal:
	python -m scripts.evaluate_conformal --samples 500 --alpha 0.10

federated:
	python -m scripts.simulate_federated --rounds 5 --clients 4

serve:
	python app.py
