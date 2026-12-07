"""End-to-end: gRPC server and HTTP gateway against a real engine thread."""
import asyncio
import json

import fakeredis.aioredis
import grpc
import httpx
import pytest
import pytest_asyncio
import torch

from engine.engine import InferenceEngine
from engine.model import GPT, PRESETS
from engine.sampling import GenParams
from engine.tokenizer import ByteTokenizer, IncrementalDecoder
from server.gateway import create_app
from server.grpc_server import serve
from server.proto import inference_pb2 as pb
from server.proto import inference_pb2_grpc as pb_grpc

TOK = ByteTokenizer()


def make_model():
    torch.manual_seed(0)
    return GPT(PRESETS["tiny"]).eval()


@pytest_asyncio.fixture
async def backend(request):
    """(engine, grpc target) with engine options taken from the test's marker."""
    opts = {"max_slots": 4, "max_queue": 64}
    marker = request.node.get_closest_marker("engine")
    if marker:
        opts.update(marker.kwargs)
    engine = InferenceEngine(make_model(), **opts)
    server, port = await serve(engine, TOK, 0, host="127.0.0.1")
    yield engine, f"127.0.0.1:{port}"
    await server.stop(grace=0)
    engine.stop()


@pytest_asyncio.fixture
async def stub(backend):
    async with grpc.aio.insecure_channel(backend[1]) as channel:
        yield pb_grpc.InferenceStub(channel)


async def wait_idle(engine, timeout=5.0):
    for _ in range(int(timeout / 0.01)):
        if engine.active_count() == 0 and engine.queue_depth() == 0:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("engine still busy")


def expected_tokens(prompt: str, n: int) -> list[int]:
    return InferenceEngine(make_model(), max_slots=1).generate(TOK.encode(prompt), GenParams(max_new_tokens=n))


# ------------------------------------------------------------------ gRPC
async def test_grpc_streams_the_same_tokens_as_the_engine(stub):
    chunks = [c async for c in stub.Generate(pb.GenerateRequest(prompt="hello world", max_new_tokens=20))]
    tokens = [t for c in chunks for t in c.token_ids]
    want = expected_tokens("hello world", 20)
    assert tokens == want
    assert "".join(c.text for c in chunks) == TOK.decode(want)
    assert chunks[-1].finish_reason in ("length", "stop")
    assert chunks[-1].usage.prompt_tokens == 11 and chunks[-1].usage.completion_tokens == len(want)
    assert all(not c.finish_reason for c in chunks[:-1])


async def test_grpc_concurrent_streams_do_not_mix(stub):
    prompts = [f"request number {i} " * (1 + i % 3) for i in range(12)]

    async def run(p):
        return [t async for c in stub.Generate(pb.GenerateRequest(prompt=p, max_new_tokens=15)) for t in c.token_ids]

    results = await asyncio.gather(*(run(p) for p in prompts))
    for p, got in zip(prompts, results):
        assert got == expected_tokens(p, 15)


async def test_client_cancel_frees_the_slot(backend, stub):
    engine, _ = backend
    call = stub.Generate(pb.GenerateRequest(prompt="abc", max_new_tokens=240))
    await call.read()
    await call.read()
    assert engine.active_count() == 1
    call.cancel()
    await wait_idle(engine)
    assert engine.stats.requests_finished["cancelled"] == 1


async def test_deadline_frees_the_slot(backend, stub):
    engine, _ = backend
    with pytest.raises(grpc.aio.AioRpcError) as err:
        async for _ in stub.Generate(pb.GenerateRequest(prompt="abc", max_new_tokens=240), timeout=0.03):
            await asyncio.sleep(0.01)  # a slow reader
    assert err.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    await wait_idle(engine)


@pytest.mark.engine(max_slots=1, max_queue=2)
async def test_backpressure_returns_resource_exhausted(backend, stub):
    async def run():
        try:
            async for _ in stub.Generate(pb.GenerateRequest(prompt="abc", max_new_tokens=200)):
                pass
            return "ok"
        except grpc.aio.AioRpcError as e:
            return e.code()

    results = await asyncio.gather(*(run() for _ in range(12)))
    assert results.count(grpc.StatusCode.RESOURCE_EXHAUSTED) >= 1
    assert results.count("ok") >= 2
    assert set(results) <= {"ok", grpc.StatusCode.RESOURCE_EXHAUSTED}


async def test_invalid_requests(stub):
    for bad in (pb.GenerateRequest(prompt=""), pb.GenerateRequest(prompt="x" * 300),
                pb.GenerateRequest(prompt_ids=[100000]), pb.GenerateRequest(prompt="x", temperature=-1)):
        with pytest.raises(grpc.aio.AioRpcError) as err:
            async for _ in stub.Generate(bad):
                pass
        assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT


async def test_health(stub):
    h = await stub.Health(pb.HealthRequest())
    assert h.ready and h.max_slots == 4 and h.scheduler in ("native", "python")


def test_incremental_decoder_holds_back_partial_characters():
    dec = IncrementalDecoder(TOK)
    out = [dec.push(t) for t in TOK.encode("né 日本")]
    assert "�" not in "".join(out)
    assert "".join(out) + dec.flush() == "né 日本"
    assert out[1] == "" and out[2] == "é"  # first byte of é is withheld


# ------------------------------------------------------------------ HTTP gateway
@pytest_asyncio.fixture
async def http(backend):
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    app = create_app(backend[1], redis, rate_limit_per_min=5, cache_ttl_s=60, request_timeout_s=30)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as client:
        yield client


async def test_http_completion_and_response_cache(http):
    body = {"prompt": "hello world", "max_tokens": 20}
    r1 = await http.post("/v1/completions", json=body)
    assert r1.status_code == 200 and r1.headers["x-inferno-cache"] == "miss"
    data = r1.json()
    want = expected_tokens("hello world", 20)
    assert data["choices"][0]["text"] == TOK.decode(want)
    assert data["usage"] == {"prompt_tokens": 11, "completion_tokens": len(want), "total_tokens": 11 + len(want)}

    r2 = await http.post("/v1/completions", json=body)
    assert r2.headers["x-inferno-cache"] == "hit"
    assert r2.json()["choices"] == data["choices"] and r2.json()["id"] != data["id"]

    # unseeded sampling is not reproducible, so it is never cached
    r3 = await http.post("/v1/completions", json=body | {"temperature": 0.8})
    assert "x-inferno-cache" not in r3.headers


async def test_http_streaming_sse(http):
    async with http.stream("POST", "/v1/completions",
                           json={"prompt": "hello world", "max_tokens": 20, "stream": True}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        lines = [line[6:] async for line in r.aiter_lines() if line.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    events = [json.loads(x) for x in lines[:-1]]
    assert "".join(e["choices"][0]["text"] for e in events) == TOK.decode(expected_tokens("hello world", 20))
    assert events[-1]["choices"][0]["finish_reason"] in ("length", "stop") and "usage" in events[-1]


async def test_http_rate_limit(http):
    headers = {"Authorization": "Bearer key-a"}
    codes = [(await http.post("/v1/completions", json={"prompt": "hi", "max_tokens": 2}, headers=headers)).status_code
             for _ in range(7)]
    assert codes == [200] * 5 + [429] * 2
    other = await http.post("/v1/completions", json={"prompt": "hi", "max_tokens": 2},
                            headers={"Authorization": "Bearer key-b"})
    assert other.status_code == 200  # limits are per key


async def test_http_error_mapping(http):
    assert (await http.post("/v1/completions", json={"prompt": ""})).status_code == 422
    assert (await http.post("/v1/completions", json={"prompt": "x" * 300})).status_code == 400
    r = await http.post("/v1/completions", json={"prompt": "x" * 300, "stream": True})
    assert r.status_code == 400  # admission errors surface before the stream starts


async def test_http_health_models_metrics(http):
    assert (await http.get("/healthz")).json()["ready"] is True
    assert (await http.get("/v1/models")).json()["data"][0]["object"] == "model"
    await http.post("/v1/completions", json={"prompt": "hi", "max_tokens": 2})
    assert 'inferno_gateway_requests_total{status="200"} 1.0' in (await http.get("/metrics")).text


async def test_gateway_reports_unavailable_backend():
    app = create_app("127.0.0.1:1", None, rate_limit_per_min=0, cache_ttl_s=0, request_timeout_s=2)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as client:
        assert (await client.get("/healthz")).status_code == 503
        assert (await client.post("/v1/completions", json={"prompt": "hi"})).status_code == 503
