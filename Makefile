.PHONY: setup ingest serve test lint eval docker

setup:
	uv sync

ingest:
	uv run finrag ingest

serve:
	uv run finrag serve

test:
	uv run pytest --cov=finrag --cov-report=term-missing

lint:
	uv run ruff check
	uv run ruff format --check
	uv run mypy

eval:
	uv run finrag eval

docker:
	docker compose up --build
