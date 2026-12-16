.PHONY: install test experiments notebook all
install:
	python -m pip install -e '.[lab]'
test:
	python -m pytest -q
experiments:
	python scripts/execute_lab2.py
notebook:
	python scripts/build_lab2.py
all: test experiments
