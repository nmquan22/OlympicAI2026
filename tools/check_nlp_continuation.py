"""Fast CPU architecture checks; also runnable inside a Kaggle notebook."""
from pathlib import Path
import torch


def check_sources(base):
    ns = {'__name__': 'nlp_continuation_check'}
    for name in ['common.py', 'lost_interpreter.py', 'moment_match.py']:
        exec(compile((Path(base) / name).read_text(), name, 'exec'), ns)
    torch.set_num_threads(2)
    ids = torch.tensor([[2, 4, 7], [2, 5, 0]])
    padded = torch.nn.functional.pad(ids, (0, 4))
    numbers = torch.zeros(2, 8)
    model = ns['ProgramBiGRU'](16, dim=8, final_state=True).eval()
    assert torch.allclose(model(ids, numbers)[0], model(padded, numbers)[0], atol=1e-6)
    typed = ns['TypedProgramGRU'](16, 6, dim=8, bidirectional=True).eval()
    token_ids = ids[:, :, None]
    ops = torch.tensor([[1, 2, 3], [1, 2, 0]])
    operands = torch.randn(2, 3, 6)
    a = typed(token_ids, ops, operands)
    b = typed(torch.nn.functional.pad(token_ids, (0, 0, 0, 2)),
              torch.nn.functional.pad(ops, (0, 2)),
              torch.nn.functional.pad(operands, (0, 0, 0, 2)))
    assert a.shape == (2,) and torch.allclose(a, b, atol=1e-6)
    (a.square().mean() + model(ids, numbers)[0].square().mean()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in typed.parameters())
    classifier = torch.nn.Sequential(torch.nn.Linear(7, 12), torch.nn.Dropout(.4), torch.nn.Linear(12, 4))
    features = [torch.randn(3, 7)]
    labels = torch.tensor([0, 1, 2])
    for config in ({'label_smoothing': .1}, {'rdrop_alpha': 1.}):
        classifier.zero_grad()
        loss = ns['moment_training_loss'](classifier, features, labels, config)
        loss.backward()
        assert loss.ndim == 0 and torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in classifier.parameters())
    print('CONTINUATION_CHECKS_PASSED: padding invariance, final-state shapes, finite gradients, smoothing and R-Drop')


if __name__ == '__main__':
    check_sources(Path(__file__).resolve().parents[1] / 'experiments/nlp_aicc/code')
