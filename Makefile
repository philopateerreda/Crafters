.PHONY: dev test eval scan lint demo seed docker-up docker-down

PYTHON ?= .venv/Scripts/python.exe
ifeq ($(wildcard $(PYTHON)),)
PYTHON := python
endif

dev:
	$(PYTHON) scripts/seed_demo_data.py
	$(PYTHON) -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

seed:
	$(PYTHON) scripts/seed_demo_data.py

test:
	$(PYTHON) -m pytest -v

eval:
	$(PYTHON) evals/run_eval.py

scan:
	$(PYTHON) scripts/secret_scan.py
	$(PYTHON) scripts/pii_guard.py

lint:
	$(PYTHON) -m ruff check .

demo:
	$(PYTHON) scripts/seed_demo_data.py
	$(PYTHON) scripts/cli_console.py "مرحبا، بدي كيكة شوكو لعشرين نفر لبكرا العصر توصيل عبدون، واكتبولي عليها عيد ميلاد سعيد يا لين" --approve

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
