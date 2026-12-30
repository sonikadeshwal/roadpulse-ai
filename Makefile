.PHONY: test-cv test-api build-ui test-all up down

test-cv:
	cv-engine/.venv/bin/pytest cv-engine/tests -v

test-api:
	cd api-gateway && npm test && npm run build

build-ui:
	cd frontend && npm run build

test-all: test-cv test-api build-ui

up:
	docker compose up --build -d

down:
	docker compose down
