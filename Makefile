IMAGE ?= yubi-illiquid-valuation
OUT   ?= $(CURDIR)/out

.PHONY: run build test calm scale local-run local-test clean

## One command: build the pinned image and run end to end on sample data (< 3 min)
run: build
	mkdir -p "$(OUT)" && chmod a+rwx "$(OUT)"  # container runs as non-root uid 1000
	docker run --rm -v "$(OUT):/app/out" $(IMAGE) run --out /app/out

build:
	docker build -t $(IMAGE) .

## Full invariant / property / adversarial / integration suite inside the container
test: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest -q -p no:cacheprovider

## Control run with no stress regime (exchangeable test window)
calm: build
	mkdir -p "$(OUT)" && chmod a+rwx "$(OUT)"  # container runs as non-root uid 1000
	docker run --rm -v "$(OUT):/app/out" $(IMAGE) run --calm --out /app/out

## 10x universe stress workload
scale: build
	mkdir -p "$(OUT)" && chmod a+rwx "$(OUT)"  # container runs as non-root uid 1000
	docker run --rm -v "$(OUT):/app/out" $(IMAGE) run --scale 10 --no-bench --out /app/out

local-run:
	PYTHONPATH=src python -m illiquid_val run --out out

local-test:
	python -m pytest -q

clean:
	rm -rf out
