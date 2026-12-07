"""gRPC front-end for the inference engine.

    python -m server.grpc_server --model random:small-byte --tokenizer byte
    python -m server.grpc_server --model hf:gpt2 --tokenizer hf:gpt2 --device cuda --dtype fp16

Every flag can also be set through an INFERNO_* environment variable
(e.g. INFERNO_MAX_SLOTS=32), which is how the container images are configured.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal

import grpc
from prometheus_client import start_http_server

from engine.engine import InferenceEngine, QueueFull
from engine.prefix_cache import PrefixCache
from engine.quantize import quantize_model, to_fp16
from engine.sampling import GenParams
from engine.tokenizer import IncrementalDecoder, load_tokenizer
from engine.weights import load_model
from server.metrics import EngineMetrics
from server.proto import inference_pb2 as pb
from server.proto import inference_pb2_grpc as pb_grpc

log = logging.getLogger("inferno.server")
DEFAULT_MAX_NEW_TOKENS = 64


class InferenceService(pb_grpc.InferenceServicer):
    def __init__(self, engine: InferenceEngine, tokenizer, model_name: str = "inferno"):
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_name = model_name

    async def Generate(self, request: pb.GenerateRequest, context: grpc.aio.ServicerContext):
        prompt_ids = list(request.prompt_ids) or self.tokenizer.encode(request.prompt)
        params = GenParams(
            max_new_tokens=request.max_new_tokens or DEFAULT_MAX_NEW_TOKENS,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p or 1.0,
            seed=request.seed if request.HasField("seed") else None,
            stop_token_ids=tuple(request.stop_token_ids),
            priority=request.priority,
        )
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def on_token(_rid, token, reason):  # called on the engine thread
            loop.call_soon_threadsafe(queue.put_nowait, (token, reason))

        try:
            rid = self.engine.submit(prompt_ids, params, on_token)
        except QueueFull:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "server is at capacity, retry later")
        except ValueError as e:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))

        decoder = IncrementalDecoder(self.tokenizer)
        finished, n_out = False, 0
        try:
            while True:
                token, reason = await queue.get()
                if reason is not None:
                    finished = True
                    yield pb.GenerateChunk(
                        text=decoder.flush(), finish_reason=reason,
                        usage=pb.Usage(prompt_tokens=len(prompt_ids), completion_tokens=n_out))
                    return
                n_out += 1
                yield pb.GenerateChunk(text=decoder.push(token), token_ids=[token])
        finally:
            # client went away, deadline passed, or the server is shutting down
            if not finished:
                self.engine.cancel(rid)

    async def Health(self, request, context):
        sched = type(self.engine.sched).__module__
        return pb.HealthReply(
            ready=True, model=self.model_name,
            scheduler="native" if sched.endswith("_sched") else "python",
            max_slots=self.engine.cache.max_slots,
            active=self.engine.active_count(), queue_depth=self.engine.queue_depth())


async def serve(engine: InferenceEngine, tokenizer, port: int, model_name: str = "inferno",
                host: str = "0.0.0.0") -> tuple[grpc.aio.Server, int]:
    """Start the engine thread and a gRPC server. Returns (server, bound_port)."""
    server = grpc.aio.server(options=[("grpc.so_reuseport", 0)])
    pb_grpc.add_InferenceServicer_to_server(InferenceService(engine, tokenizer, model_name), server)
    bound = server.add_insecure_port(f"{host}:{port}")
    engine.start()
    await server.start()
    return server, bound


def _env(name: str, default):
    return os.environ.get(f"INFERNO_{name.upper()}", default)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=_env("model", "random:small-byte"),
                   help="random:<preset> | hf:<name> | <checkpoint dir>")
    p.add_argument("--tokenizer", default=_env("tokenizer", "byte"), help="byte | hf:<name>")
    p.add_argument("--device", default=_env("device", "cpu"))
    p.add_argument("--dtype", default=_env("dtype", "fp32"), choices=["fp32", "fp16"])
    p.add_argument("--quantize", type=int, default=int(_env("quantize", 0)), choices=[0, 4, 8],
                   help="weight-only quantization bits (0 = off)")
    p.add_argument("--max-slots", type=int, default=int(_env("max_slots", 16)))
    p.add_argument("--max-seq-len", type=int, default=int(_env("max_seq_len", 0)), help="0 = model context")
    p.add_argument("--max-queue", type=int, default=int(_env("max_queue", 256)))
    p.add_argument("--max-prefill-tokens", type=int, default=int(_env("max_prefill_tokens", 2048)))
    p.add_argument("--prefix-cache-mb", type=int, default=int(_env("prefix_cache_mb", 0)), help="0 = off")
    p.add_argument("--port", type=int, default=int(_env("port", 50051)))
    p.add_argument("--metrics-port", type=int, default=int(_env("metrics_port", 9100)), help="0 = off")
    return p.parse_args(argv)


def build_engine(args: argparse.Namespace) -> tuple[InferenceEngine, object]:
    model = load_model(args.model, args.device)
    if args.quantize:
        quantize_model(model, args.quantize)
    if args.dtype == "fp16":
        to_fp16(model)
    tokenizer = load_tokenizer(args.tokenizer)
    if tokenizer.vocab_size > model.cfg.vocab_size:
        raise SystemExit(f"tokenizer vocab ({tokenizer.vocab_size}) is larger than the model's "
                         f"({model.cfg.vocab_size}); pick a matching --tokenizer")
    engine = InferenceEngine(
        model, max_slots=args.max_slots, max_seq_len=args.max_seq_len or None,
        max_queue=args.max_queue, max_prefill_tokens=args.max_prefill_tokens,
        prefix_cache=PrefixCache(args.prefix_cache_mb << 20) if args.prefix_cache_mb else None,
        metrics=EngineMetrics() if args.metrics_port else None)
    return engine, tokenizer


async def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    engine, tokenizer = build_engine(args)
    if args.metrics_port:
        start_http_server(args.metrics_port)
    server, port = await serve(engine, tokenizer, args.port, model_name=args.model)
    log.info("serving %s on :%d (%d slots, %s scheduler, %.0f MB KV cache)", args.model, port,
             args.max_slots, type(engine.sched).__module__, engine.cache.nbytes() / 2**20)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    await stop.wait()
    log.info("shutting down")
    await server.stop(grace=5)
    engine.stop()


if __name__ == "__main__":
    asyncio.run(main())
