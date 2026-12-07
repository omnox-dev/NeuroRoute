.PHONY: dev benchmark test

dev:
	cd backend && uvicorn app.main:app --host 127.0.0.1 --port 4000 --reload

benchmark:
	python backend/bench/run_benchmark.py --mock

test:
	cd backend && pytest tests -v
