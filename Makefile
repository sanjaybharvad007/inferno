PY ?= python3
BUILD := build/scheduler

.PHONY: build scheduler proto test test-cpp tsan bench bench-opt bench-sched serve gateway docker up clean

build: scheduler proto            ## build the C++ scheduler module and gRPC stubs

scheduler:                        ## C++ scheduler -> engine/_sched*.so
	cmake -S scheduler -B $(BUILD) -Dpybind11_DIR=$$($(PY) -m pybind11 --cmakedir) -DPython_EXECUTABLE=$$(which $(PY))
	cmake --build $(BUILD) -j

proto:                            ## server/proto/inference_pb2*.py
	$(PY) -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. server/proto/inference.proto

test: build test-cpp              ## everything
	$(PY) -m pytest -q

test-cpp: scheduler
	ctest --test-dir $(BUILD) --output-on-failure

tsan:                             ## C++ tests under ThreadSanitizer
	cmake -S scheduler -B build/tsan -DINFERNO_SANITIZE=ON -DINFERNO_BUILD_PYTHON=OFF
	cmake --build build/tsan -j
	ctest --test-dir build/tsan --output-on-failure

MODEL ?= random:gpt2
DEVICE ?= cpu
bench:                            ## in-process throughput / latency (make bench MODEL=hf:gpt2 DEVICE=cuda)
	$(PY) -m bench.run_local --model $(MODEL) --device $(DEVICE)
bench-opt:
	$(PY) -m bench.optimizations --model $(MODEL) --device $(DEVICE)
bench-sched:
	$(PY) -m bench.scheduler_overhead

serve:                            ## gRPC inference server on :50051, metrics on :9100
	$(PY) -m server.grpc_server --model $(MODEL) --device $(DEVICE)
gateway:                          ## OpenAI-compatible HTTP gateway on :8000
	$(PY) -m uvicorn server.gateway:app --host 0.0.0.0 --port 8000

docker:
	docker build -f deploy/Dockerfile -t inferno:latest .
up:                               ## engine + gateway + redis + prometheus + grafana
	docker compose -f deploy/docker-compose.yml up --build

clean:
	rm -rf build engine/_sched*.so server/proto/*_pb2*.py .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
