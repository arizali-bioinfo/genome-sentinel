.PHONY: install run train audit test clean

install:
	pip install -r requirements.txt

run:            ## start the dashboard on http://127.0.0.1:5000
	python run.py

train:          ## train and compare models, persist the winner
	python scripts/train_cli.py --data data/splice_junction.csv --k 4 --positional

audit:          ## train plus the full robustness audit and an experiment record
	python scripts/train_cli.py --data data/splice_junction.csv --k 4 --positional --audit

test:
	python -m pytest -q

clean:
	rm -rf models/best reports/*.json reports/*.md .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
