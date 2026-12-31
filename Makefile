# The commands for working on Athena. `make` lists them.

# backend_env once `make setup` has put the test tools in it, otherwise python3
PYTHON := $(shell backend_env/bin/python -c 'import pytest, ruff' 2>/dev/null && echo "$$PWD/backend_env/bin/python" || echo python3)

.DEFAULT_GOAL := help
.PHONY: help setup dev app test test-backend test-frontend lint check build

help:           ## list the commands
	@grep -hE '^[a-z-]+: .*##|^[a-z-]+:  *##' $(MAKEFILE_LIST) | sed -E 's/^([a-z-]+):[^#]*## /  make \1	/' | expand -t 24

setup:          ## create backend_env and install everything, tests and linter included
	@SETUP=1 bash -c 'source scripts/python.sh && "$$PWD/backend_env/bin/python" -m pip install --disable-pip-version-check -r backend/requirements-dev.txt'
	cd frontend && npm install

dev:            ## run the API and the web app, both reloading on changes (ctrl-c stops both)
	@trap 'kill 0' INT TERM EXIT; ./start_backend.sh & ./start_frontend.sh & wait

app:            ## build the web app and run everything as one process
	./start_app.sh

test: test-backend test-frontend    ## run all the tests

test-backend:   ## run the backend's tests (no model or network needed)
	$(PYTHON) -m pytest -q

test-frontend:  ## run the web app's tests
	cd frontend && npm run test:ci

lint:           ## check the code with ruff and eslint
	$(PYTHON) -m ruff check .
	cd frontend && npm run lint

build:          ## build the web app
	cd frontend && npm run build

check: lint test build   ## everything CI checks
