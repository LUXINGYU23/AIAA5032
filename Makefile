PYTHON ?= .venv/bin/python
PNPM ?= pnpm
NODE ?= node

.PHONY: setup build test test-integration doctor data coloring training images report
setup:
	./scripts/setup.sh
build:
	$(PNPM) --dir harnesses/pi run build
test:
	$(PYTHON) -m pytest -q
	$(PNPM) --dir harnesses/pi test
test-integration: build
	RESEARCH_TEST_PI=1 $(PYTHON) -m pytest tests/test_pi_pipeline.py -q
doctor:
	$(PYTHON) scripts/doctor.py --config configs/coloring_local.json
data:
	$(PYTHON) scripts/prepare_coloring.py
	$(PYTHON) scripts/prepare_wikitext.py
coloring:
	$(PYTHON) -m research_loop.cli run --config configs/coloring_local.json --output runs/coloring-local
training:
	$(PYTHON) -m research_loop.cli run --config configs/training_wikitext_local.json --output runs/training-local
images:
	docker build -t research-common:0.1 tasks/common
	$(NODE) harnesses/pi/dist/build-task-guest.js --task coloring --cache-dir .cache/harness
	$(NODE) harnesses/pi/dist/build-task-guest.js --task training --cache-dir .cache/harness
	$(NODE) harnesses/pi/dist/build-task-guest.js --task sequence --cache-dir .cache/harness

report:
	$(PYTHON) scripts/render_results.py
	$(PYTHON) scripts/report_coloring.py --output reports/coloring
