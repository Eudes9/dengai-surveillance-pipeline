.PHONY: up down ingest clean features model signal pipeline report

up:
	docker compose up -d

down:
	docker compose down

ingest:
	python src/ingestion/load_to_db.py

clean:
	python src/cleaning/clean_data.py

features:
	python src/features/build_features.py

model:
	python src/models/train_model.py

signal:
	python src/models/detect_signal.py

pipeline: ingest clean features model signal

report:
	quarto render dashboard/report.qmd
