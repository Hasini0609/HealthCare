PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: install data train run test clean

install:
	python3 -m venv .venv
	$(PIP) install -r requirements-dev.txt

data:
	$(PY) -m ml.generate_data

train:
	$(PY) -m ml.train

run:
	$(PY) -m uvicorn app.main:app --reload

test:
	$(PY) -m pytest --cov=app --cov=ml --cov-report=term-missing

clean:
	rm -rf models/*.joblib healthtrack.db .pytest_cache .coverage htmlcov
