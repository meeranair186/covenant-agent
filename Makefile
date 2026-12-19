.PHONY: install data test lint eval compare api dashboard demo docker

install:
	pip install -e ".[dashboard,dev]"

data:
	python scripts/generate_data.py

test:
	pytest -q

lint:
	ruff check .

eval:
	python evals/run_extraction_eval.py

compare:
	python evals/compare_checkers.py

api:
	uvicorn covenant_monitor.api.main:app --reload

dashboard:
	streamlit run dashboard/app.py

demo:
	covmon run data/samples/sample_agreement.pdf data/samples/loan_tape_stressed.csv \
		--covenants data/samples/sample_agreement.labels.json \
		--outstanding $$(python -c "import json;print(json.load(open('data/samples/manifest.json'))['tapes']['stressed']['facility_outstanding'])") \
		--as-of 2026-11-30

docker:
	docker compose up --build
