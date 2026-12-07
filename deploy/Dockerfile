# One image for both the inference server and the HTTP gateway.
#
#   docker build -f deploy/Dockerfile -t inferno .
#   docker build -f deploy/Dockerfile -t inferno:cpu \
#       --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu .   # smaller, CPU only
#
# The default PyTorch wheel bundles its CUDA runtime, so the default image
# uses a GPU when run with the NVIDIA container runtime (--gpus all).
FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app
ARG TORCH_INDEX_URL=""
COPY requirements.txt .
RUN pip install --no-cache-dir ${TORCH_INDEX_URL:+--extra-index-url $TORCH_INDEX_URL} -r requirements.txt \
    && pip install --no-cache-dir pybind11 grpcio-tools
COPY engine engine
COPY scheduler scheduler
COPY server server
COPY tools tools
RUN cmake -S scheduler -B /tmp/build -DINFERNO_BUILD_TESTS=OFF \
        -Dpybind11_DIR=$(python -m pybind11 --cmakedir) -DPython_EXECUTABLE=$(which python) \
    && cmake --build /tmp/build -j \
    && python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. server/proto/inference.proto

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 inferno
COPY --from=build /opt/venv /opt/venv
COPY --from=build /app /app
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /app
USER inferno
EXPOSE 50051 9100 8000
CMD ["python", "-m", "server.grpc_server"]
