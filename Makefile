.PHONY: all test experiments report
all: test experiments report

test:
	python3 -m pytest -q

experiments:
	python3 experiments/run_all.py

report:
	python3 scripts/report.py
