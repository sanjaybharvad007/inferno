"""Model correctness: parity with the reference implementation and cache exactness."""
import pytest
import torch

from engine.model import GPT, ModelConfig
from engine.weights import load_checkpoint, load_hf_state_dict, save_checkpoint


def test_logits_match_huggingface_gpt2():
    """Same weights, same input -> same logits as transformers' GPT-2.

    Uses a randomly initialised reference model so the test needs no download;
    the architecture and weight layout are what is being checked.
    """
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    hf_cfg = transformers.GPT2Config(vocab_size=1000, n_positions=128, n_embd=96, n_layer=3, n_head=4)
    hf = transformers.GPT2LMHeadModel(hf_cfg).eval()
    ours = GPT(ModelConfig(vocab_size=1000, n_positions=128, n_embd=96, n_layer=3, n_head=4)).eval()
    load_hf_state_dict(ours, hf.state_dict())

    ids = torch.randint(0, 1000, (3, 50))
    with torch.no_grad():
        expected = hf(ids).logits
        got = ours(ids)
    assert torch.allclose(got, expected, atol=1e-4), (got - expected).abs().max()


def test_cached_decode_matches_full_forward(tiny_model):
    """Prefill + token-by-token decode through the cache == stateless forward."""
    ids = torch.randint(0, 256, (1, 40))
    cache = tiny_model.new_cache(max_slots=4)
    slot = torch.tensor([2])
    with torch.no_grad():
        full = tiny_model(ids)[0]  # [40, vocab]
        got = [tiny_model.forward_slots(cache, slot, ids[:, :10])[0]]
        for i in range(10, 40):
            got.append(tiny_model.forward_slots(cache, slot, ids[:, i:i + 1])[0])
    got = torch.stack(got)
    assert torch.allclose(got, full[9:], atol=1e-4)
    assert int(cache.lengths[2]) == 40


def test_padded_batch_prefill_is_exact(tiny_model):
    """Right-padded rows of different lengths give the same logits as running alone."""
    lens = [5, 17, 9]
    prompts = [torch.randint(0, 256, (n,)) for n in lens]
    batch = torch.zeros(3, max(lens), dtype=torch.long)
    for i, p in enumerate(prompts):
        batch[i, : len(p)] = p
    cache = tiny_model.new_cache(max_slots=8)
    with torch.no_grad():
        got = tiny_model.forward_slots(cache, torch.tensor([6, 0, 3]), batch, torch.tensor(lens))
        for i, p in enumerate(prompts):
            alone = tiny_model(p[None])[0, -1]
            assert torch.allclose(got[i], alone, atol=1e-4)
    assert cache.lengths.tolist() == [17, 0, 0, 9, 0, 0, 5, 0]


def test_chunked_extension_of_warm_slots(tiny_model):
    """Appending multi-token chunks to slots that already hold different lengths."""
    a, b = torch.randint(0, 256, (30,)), torch.randint(0, 256, (22,))
    cache = tiny_model.new_cache(max_slots=2)
    with torch.no_grad():
        tiny_model.forward_slots(cache, torch.tensor([0]), a[None, :12])
        tiny_model.forward_slots(cache, torch.tensor([1]), b[None, :3])
        chunk = torch.zeros(2, 19, dtype=torch.long)
        chunk[0, :18] = a[12:]
        chunk[1, :19] = b[3:]
        got = tiny_model.forward_slots(cache, torch.tensor([0, 1]), chunk, torch.tensor([18, 19]), return_all=True)
        assert torch.allclose(got[0, :18], tiny_model(a[None])[0, 12:], atol=1e-4)
        assert torch.allclose(got[1, :19], tiny_model(b[None])[0, 3:], atol=1e-4)


def test_slot_overflow_is_rejected(tiny_model):
    cache = tiny_model.new_cache(max_slots=1, max_seq_len=8)
    with pytest.raises(ValueError):
        tiny_model.forward_slots(cache, torch.tensor([0]), torch.zeros(1, 9, dtype=torch.long))


def test_checkpoint_roundtrip(tiny_model, tmp_path):
    save_checkpoint(tiny_model, tmp_path / "ckpt")
    again = load_checkpoint(tmp_path / "ckpt")
    ids = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        assert torch.equal(again(ids), tiny_model(ids))
