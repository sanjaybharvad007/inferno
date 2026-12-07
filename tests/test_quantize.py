import copy

import torch

from engine.model import GPT, PRESETS
from engine.quantize import QuantLinear, model_bytes, quantize_model


def test_int8_weight_error_is_bounded_by_half_a_step():
    lin = torch.nn.Linear(64, 32)
    q = QuantLinear(lin, bits=8)
    err = (q.dequantized() - lin.weight).abs()
    assert torch.all(err <= q.scale / 2 + 1e-7)
    assert q.weight_q.dtype == torch.int8


def test_quantized_model_stays_close_and_shrinks():
    torch.manual_seed(0)
    model = GPT(PRESETS["small-byte"]).eval()
    ids = torch.randint(0, 256, (2, 64))
    with torch.no_grad():
        ref = model(ids)
        q8 = quantize_model(copy.deepcopy(model), bits=8)
        q4 = quantize_model(copy.deepcopy(model), bits=4)
        out8, out4 = q8(ids), q4(ids)
    cos8 = torch.cosine_similarity(ref.flatten(), out8.flatten(), dim=0)
    cos4 = torch.cosine_similarity(ref.flatten(), out4.flatten(), dim=0)
    assert cos8 > 0.999
    assert cos8 > cos4 > 0.8  # 4-bit is measurably worse than 8-bit
    assert (ref.argmax(-1) == out8.argmax(-1)).float().mean() > 0.9
    assert model_bytes(q8) < 0.35 * model_bytes(model)


def test_quantized_model_works_with_kv_cache():
    torch.manual_seed(0)
    model = quantize_model(GPT(PRESETS["tiny"]).eval())
    ids = torch.randint(0, 256, (1, 20))
    cache = model.new_cache(1)
    with torch.no_grad():
        cached = model.forward_slots(cache, torch.tensor([0]), ids)
        assert torch.allclose(cached[0], model(ids)[0, -1], atol=1e-4)
