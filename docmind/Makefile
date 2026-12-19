export PYTHONPATH := src

test:
	pytest -q
eval:
	python -m docmind.evaluate
serve:
	uvicorn docmind.api:app --reload
docker:
	docker build -t docmind . && docker run -p 8000:8000 docmind
