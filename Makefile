.PHONY: install clean notebook

install:
	pip install -e .
	pip install -r requirements.txt

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

notebook:
	jupyter lab notebooks/stock_market_modeling.ipynb
