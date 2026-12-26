import pytest
import torch
from transalpha.config import DEFAULTS
from transalpha.data import Panel, split_file
from transalpha.models import MODELS, VARIANTS, build
from transalpha.train import chunks, loss


def test_registry_and_ablations():
    assert len(set(MODELS)) == 18
    net = build("transalpha", 400)
    for name, prefix in zip(VARIANTS[1:], ["csd.", "temporal_gate."]):
        ablation = build(name, 400)
        expected = {k: v for k, v in net.state_dict().items() if not k.startswith(prefix)}
        ablation.load_state_dict(expected)
        assert set(ablation.state_dict()) == set(expected)


@pytest.mark.parametrize("name", MODELS)
def test_training_step(market, name):
    panel = Panel(split_file(market / "processed" / "csi300", "train"))
    x, y = panel.batch(0, "cpu")
    torch.manual_seed(42)
    model = build(name, x.size(-1))
    if name in VARIANTS:
        assert len(chunks(model, x, DEFAULTS["training"]["chunk_size"])) == 1
    pred = model(x).flatten()
    assert pred.shape == y.shape
    objective = loss(pred, y, DEFAULTS["loss"]) if name in VARIANTS else (pred - y).square().mean()
    objective.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    with torch.inference_mode():
        assert torch.isfinite(model.eval()(x)).all()
