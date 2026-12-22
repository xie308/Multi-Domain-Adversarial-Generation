import argparse
import json
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from mdgan.models import AdaLIN, SpectralBranch, build_models
from mdgan.swin import SwinBlock, shift_mask
from mdgan.data import DomainDataset
from train import make_optimizers, step
from runtime import load_config, seed_all, save_image, EMA, checkpoint, read_checkpoint

ROOT = Path(__file__).resolve().parent


class NumericalTests(unittest.TestCase):
    def test_adalin_endpoints_and_style_dependent_gate(self):
        m = AdaLIN(4, 3).double()
        x, s = torch.randn(2, 4, 5, 7, dtype=torch.double), torch.randn(2, 3, dtype=torch.double)
        with torch.no_grad():
            m.affine.weight.zero_()
            m.rho.weight.zero_()
            m.rho.bias.fill_(50)
        instance = (x - x.mean((2, 3), keepdim=True)) / (x.var((2, 3), unbiased=False, keepdim=True).sqrt() + 1e-5)
        torch.testing.assert_close(m(x, s), instance)
        with torch.no_grad():
            m.rho.bias.fill_(-50)
        layer = (x - x.mean((1, 2, 3), keepdim=True)) / (x.var((1, 2, 3), unbiased=False, keepdim=True).sqrt() + 1e-5)
        torch.testing.assert_close(m(x, s), layer)

    def test_shifted_windows_do_not_wrap_image_edges(self):
        mask = shift_mask(8, 8, 4, 2, 'cpu')
        self.assertTrue(mask[-1, 0, -1])
        self.assertFalse(mask[0].any())
        m = SwinBlock(2, heads=1, window=4, shifted=True)
        m.norm1 = nn.Identity()
        m.norm2 = nn.Identity()
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
            m.qkv.weight[4:6] = torch.eye(2)
            m.output.weight.copy_(torch.eye(2))
        x = torch.zeros(1, 2, 8, 8)
        x[..., 7, 7] = 1
        self.assertEqual(m(x)[..., 0, 0].abs().sum().item(), 0.)
        x = torch.randn(1, 8, 9, 13, requires_grad=True)
        y = SwinBlock(8, heads=2, window=4, shifted=True)(x)
        self.assertEqual(y.shape, x.shape)
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_fft_branch_is_differentiable_at_constant_images(self):
        m = SpectralBranch(8, scales=(1, 2))
        x = torch.zeros(2, 3, 32, 32, requires_grad=True)
        output = m(x)
        output.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(output).all())

    def test_domain_first_inverse_frequency_sampling(self):
        cfg = load_config(ROOT / 'configs/smoke.yaml')
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            for name, count in zip(cfg['data']['domains'], [6, 2, 3]):
                for i in range(count):
                    save_image(torch.zeros(3, 32, 32), Path(folder) / name / ('%d.png' % i))
            data = DomainDataset(folder, cfg)
            torch.testing.assert_close(data.probabilities, torch.tensor([1 / 6, 1 / 2, 1 / 3]))
            self.assertEqual(data[0]['source_label'].item(), 0)


def integration(device):
    seed_all(42)
    config = load_config(ROOT / 'configs/smoke.yaml')
    nets = build_models(config).to(device)
    ema = EMA(nets, .99)
    optimizers = make_optimizers(nets, config)
    batch = {k: torch.rand(2, 3, 32, 32, device=device) * 2 - 1 for k in ('source', 'reference', 'reference2')}
    batch['source_label'] = torch.tensor([0, 0], device=device)
    batch['target_label'] = torch.tensor([1, 2], device=device)
    history = []
    for _ in range(2):
        history.append(step(nets, optimizers, batch, config))
        ema.update(nets)
        assert all(torch.isfinite(p.grad).all() for p in nets.parameters() if p.grad is not None)
    for key in ('G', 'E', 'M', 'D'):
        assert sum(float(p.grad.abs().sum()) for p in nets[key].parameters() if p.grad is not None) > 0
    checks = {name: float(p.grad.abs().sum()) for name, p in nets.named_parameters() if p.grad is not None}
    assert any(v > 0 for k, v in checks.items() if 'swin.bias' in k)
    assert any(v > 0 for k, v in checks.items() if '.rho.' in k)
    assert any(v > 0 for k, v in checks.items() if 'D.spectral.filters' in k)
    nets.eval()
    with torch.no_grad():
        z = torch.randn(2, config['model']['latent_dim'], device=device)
        style = nets['M'](z, batch['target_label'])
        expected = nets['G'](batch['source'], style)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        path = Path(folder) / 'test.pt'
        checkpoint(path, model=nets.state_dict(), ema=ema.model.state_dict())
        other = build_models(config).to(device).eval()
        other.load_state_dict(read_checkpoint(path, device)['model'])
        with torch.no_grad():
            actual = other['G'](batch['source'], other['M'](z, batch['target_label']))
        torch.testing.assert_close(actual, expected)
    for switches in (dict(use_swin=False), dict(use_adalin=False), dict(use_spectral=False)):
        cfg = load_config(ROOT / 'configs/smoke.yaml')
        cfg['model'].update(switches)
        candidate = build_models(cfg).to(device).eval()
        with torch.no_grad():
            image = candidate['G'](batch['source'], style)
            candidate['D'](image, batch['target_label'])
    return dict(training_steps=history, parameters={k: sum(p.numel() for p in net.parameters()) for k, net in nets.items()},
                all_four_networks_receive_gradients=True, swin_adalin_spectral_gradients=True,
                checkpoint_roundtrip=True, ablation_builds=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    torch.set_num_threads(4)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NumericalTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    report = dict(purpose='Engineering checks only; not generation quality or detection accuracy',
                  torch=torch.__version__, device=args.device, numerical_tests=result.testsRun, **integration(args.device))
    (ROOT / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
