"""OpenAI-compatible HTTP gateway in front of the gRPC inference server.

    INFERNO_GRPC_TARGET=localhost:50051 uvicorn server.gateway:app --port 8000

    POST /v1/completions   (stream or not)    GET /v1/models
    GET  /healthz                             GET /metrics

Optional Redis (REDIS_URL) adds per-key rate limiting and a response cache for
deterministic requests. Without Redis both are simply off.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid

import grpc
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, generate_latest
from pydantic import BaseModel, Field

from server.proto import inference_pb2 as pb
from server.proto import inference_pb2_grpc as pb_grpc

_GRPC_TO_HTTP = {
    grpc.StatusCode.INVALID_ARGUMENT: 400,
    grpc.StatusCode.RESOURCE_EXHAUSTED: 429,
    grpc.StatusCode.DEADLINE_EXCEEDED: 504,
    grpc.StatusCode.UNAVAILABLE: 503,
}


class CompletionRequest(BaseModel):
    model: str = "inferno"
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=64, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    seed: int | None = None
    stream: bool = False
    priority: int = Field(default=0, ge=-10, le=10)

    def to_grpc(self) -> pb.GenerateRequest:
        req = pb.GenerateRequest(prompt=self.prompt, max_new_tokens=self.max_tokens,
                                 temperature=self.temperature, top_k=self.top_k, top_p=self.top_p,
                                 priority=self.priority)
        if self.seed is not None:
            req.seed = self.seed
        return req

    def cache_key(self) -> str | None:
        """Only requests with a reproducible answer are cacheable."""
        if self.stream or (self.temperature > 0 and self.seed is None):
            return None
        body = self.model_dump(exclude={"stream", "priority"})
        return "inferno:cache:" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def create_app(grpc_target: str | None = None, redis_client=None, *, rate_limit_per_min: int | None = None,
               cache_ttl_s: int | None = None, request_timeout_s: float | None = None) -> FastAPI:
    grpc_target = grpc_target or os.environ.get("INFERNO_GRPC_TARGET", "localhost:50051")
    rate_limit = int(os.environ.get("INFERNO_RATE_LIMIT_PER_MIN", 0)) if rate_limit_per_min is None else rate_limit_per_min
    cache_ttl = int(os.environ.get("INFERNO_CACHE_TTL_S", 300)) if cache_ttl_s is None else cache_ttl_s
    timeout = float(os.environ.get("INFERNO_REQUEST_TIMEOUT_S", 120)) if request_timeout_s is None else request_timeout_s
    if redis_client is None and os.environ.get("REDIS_URL"):
        import redis.asyncio as aioredis
        redis_client = aioredis.from_url(os.environ["REDIS_URL"], decode_responses=True)

    app = FastAPI(title="Inferno gateway", version="1.0")
    registry = CollectorRegistry()
    http_requests = Counter("inferno_gateway_requests_total", "HTTP completions by status", ["status"], registry=registry)
    cache_events = Counter("inferno_gateway_cache_total", "Response cache lookups", ["result"], registry=registry)
    state: dict = {}

    def stub() -> pb_grpc.InferenceStub:
        if "stub" not in state:  # created lazily so it binds to the running event loop
            # round_robin spreads calls across engine replicas behind a headless service
            state["channel"] = grpc.aio.insecure_channel(
                grpc_target, options=[("grpc.lb_policy_name", "round_robin")])
            state["stub"] = pb_grpc.InferenceStub(state["channel"])
        return state["stub"]

    def fail(status: int, message: str):
        http_requests.labels(str(status)).inc()
        raise HTTPException(status, message)

    async def check_rate_limit(request: Request) -> None:
        if not (redis_client and rate_limit):
            return
        auth = request.headers.get("authorization", "")
        who = auth.removeprefix("Bearer ").strip() or (request.client.host if request.client else "anon")
        key = f"inferno:rl:{hashlib.sha256(who.encode()).hexdigest()[:16]}:{int(time.time() // 60)}"
        try:
            count = await redis_client.incr(key)
            if count == 1:
                await redis_client.expire(key, 60)
        except Exception:
            return  # Redis down: fail open rather than take the API down with it
        if count > rate_limit:
            http_requests.labels("429").inc()
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(60 - int(time.time()) % 60)})

    def envelope(cid: str, model: str, text: str, finish: str | None, usage: pb.Usage | None = None) -> dict:
        out = {"id": cid, "object": "text_completion", "created": int(time.time()), "model": model,
               "choices": [{"index": 0, "text": text, "finish_reason": finish}]}
        if usage is not None:
            out["usage"] = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                            "total_tokens": usage.prompt_tokens + usage.completion_tokens}
        return out

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request):
        await check_rate_limit(request)
        cid = "cmpl-" + uuid.uuid4().hex[:24]

        if body.stream:
            call = stub().Generate(body.to_grpc(), timeout=timeout)
            # Pull the first chunk before committing to a 200 so that admission
            # errors (queue full, bad input) still surface as proper HTTP statuses.
            try:
                first = await call.read()
            except grpc.aio.AioRpcError as e:
                fail(_GRPC_TO_HTTP.get(e.code(), 502), e.details() or "upstream error")

            async def events():
                try:
                    chunk = first
                    while chunk is not grpc.aio.EOF:
                        # one event per token, even when its text is withheld mid-character,
                        # so clients can measure true inter-token timing
                        usage = chunk.usage if chunk.finish_reason else None
                        data = envelope(cid, body.model, chunk.text, chunk.finish_reason or None, usage)
                        yield f"data: {json.dumps(data)}\n\n"
                        chunk = await call.read()
                    yield "data: [DONE]\n\n"
                except grpc.aio.AioRpcError as e:
                    yield f"data: {json.dumps({'error': {'message': e.details(), 'code': e.code().name}})}\n\n"
                finally:
                    call.cancel()  # no-op if finished; frees the slot if the client disconnected

            http_requests.labels("200").inc()
            return StreamingResponse(events(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        key = body.cache_key() if (redis_client and cache_ttl) else None
        if key:
            try:
                hit = await redis_client.get(key)
            except Exception:
                hit = None
            if hit:
                cache_events.labels("hit").inc()
                http_requests.labels("200").inc()
                return JSONResponse(json.loads(hit) | {"id": cid}, headers={"x-inferno-cache": "hit"})
            cache_events.labels("miss").inc()

        text, finish, usage = [], None, None
        try:
            async for chunk in stub().Generate(body.to_grpc(), timeout=timeout):
                text.append(chunk.text)
                if chunk.finish_reason:
                    finish, usage = chunk.finish_reason, chunk.usage
        except grpc.aio.AioRpcError as e:
            fail(_GRPC_TO_HTTP.get(e.code(), 502), e.details() or "upstream error")
        result = envelope(cid, body.model, "".join(text), finish, usage)
        if key:
            try:
                await redis_client.set(key, json.dumps(result), ex=cache_ttl)
            except Exception:
                pass
        http_requests.labels("200").inc()
        return JSONResponse(result, headers={"x-inferno-cache": "miss"} if key else None)

    @app.get("/v1/models")
    async def models():
        try:
            h = await stub().Health(pb.HealthRequest(), timeout=5)
        except grpc.aio.AioRpcError:
            raise HTTPException(503, "inference server unavailable")
        return {"object": "list", "data": [{"id": h.model, "object": "model", "owned_by": "inferno"}]}

    @app.get("/healthz")
    async def healthz():
        try:
            h = await stub().Health(pb.HealthRequest(), timeout=5)
        except grpc.aio.AioRpcError:
            raise HTTPException(503, "inference server unavailable")
        return {"ready": h.ready, "model": h.model, "scheduler": h.scheduler, "max_slots": h.max_slots,
                "active": h.active, "queue_depth": h.queue_depth}

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
