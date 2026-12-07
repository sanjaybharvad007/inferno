import torch

from engine.sampling import GenParams, make_generator, sample


def gens(n, seed=0):
    return [make_generator(seed + i) for i in range(n)]


def test_temperature_zero_is_argmax():
    logits = torch.randn(5, 100)
    out = sample(logits, [GenParams()] * 5, gens(5))
    assert torch.equal(out, logits.argmax(-1))


def test_top_k_restricts_support():
    logits = torch.randn(1, 500)
    allowed = set(logits[0].topk(5).indices.tolist())
    p, g = [GenParams(temperature=2.0, top_k=5)], gens(1)
    assert {int(sample(logits, p, g)) for _ in range(300)} <= allowed


def test_top_p_restricts_support():
    logits = torch.tensor([[10.0, 9.0, 0.0, -1.0, -2.0]])  # two tokens hold ~all the mass
    p, g = [GenParams(temperature=1.0, top_p=0.9)], gens(1)
    assert {int(sample(logits, p, g)) for _ in range(300)} <= {0, 1}


def test_top_p_always_keeps_one_token():
    logits = torch.tensor([[5.0, 1.0, 0.0]])
    p, g = [GenParams(temperature=1.0, top_p=1e-6)], gens(1)
    assert {int(sample(logits, p, g)) for _ in range(50)} == {0}


def test_sampled_distribution_matches_softmax():
    logits = torch.tensor([[1.0, 0.0, -1.0, 2.0]])
    p, g = [GenParams(temperature=1.0)], gens(1, seed=7)
    counts = torch.zeros(4)
    for _ in range(20_000):
        counts[int(sample(logits, p, g))] += 1
    assert torch.allclose(counts / counts.sum(), logits[0].softmax(-1), atol=0.015)


def test_mixed_batch_and_per_request_seeds():
    logits = torch.randn(4, 200)
    params = [GenParams(), GenParams(temperature=1.0, seed=1), GenParams(), GenParams(temperature=1.0, seed=1)]
    out = sample(logits, params, [make_generator(p.seed) for p in params])
    assert out[0] == logits[0].argmax() and out[2] == logits[2].argmax()
    # row 1 sampled alone with the same seed gives the same token as in the batch
    alone = sample(logits[1:2], [params[1]], [make_generator(1)])
    assert out[1] == alone[0]
