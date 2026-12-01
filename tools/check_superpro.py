"""Real CUDA smoke test. Run from the project root after installation."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openpoints.utils import EasyConfig
from openpoints.models import build_model_from_cfg
assert torch.cuda.is_available(), 'CUDA GPU required'
torch.cuda.set_device(0)
for suffix in ('001', '01'):
    cfg = EasyConfig()
    cfg.load(f'cfgs/s3dis/pointnext-l-uni-{suffix}.yaml', recursive=True)
    model = build_model_from_cfg(cfg.model).cuda().train()
    data = {'pos': torch.rand(2, 512, 3, device='cuda'), 'x': torch.rand(2, 4, 512, device='cuda')}
    out = model(data)
    assert out.shape == (2, 13, 512), out.shape
    target = torch.randint(13, (2, 512), device='cuda')
    target[:, 1:] = -100
    loss = torch.nn.functional.cross_entropy(out, target, ignore_index=-100)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.propagation.mu_raw.grad is not None
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    torch.optim.AdamW(model.parameters(), lr=1e-4).step()
    model.eval()
    with torch.no_grad():
        assert torch.isfinite(model(data)).all()
    print(suffix, 'CUDA forward/backward/optimizer/eval PASS')
    del model, out, loss
    torch.cuda.empty_cache()
