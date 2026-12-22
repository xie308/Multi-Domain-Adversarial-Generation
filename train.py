import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from mdgan.models import build_models
from mdgan.data import DomainDataset
from mdgan.losses import discriminator_loss, generator_loss
from runtime import EMA, load_config, seed_all, checkpoint, read_checkpoint, rng_state, restore_rng, append_log


def step(nets, optimizers, batch, config):
    nets['D'].requires_grad_(True)
    optimizers['D'].zero_grad(set_to_none=True)
    d_loss, logs = discriminator_loss(nets, batch, config)
    if not torch.isfinite(d_loss):
        raise FloatingPointError('Non-finite discriminator loss')
    d_loss.backward()
    optimizers['D'].step()
    nets['D'].requires_grad_(False)
    for name in ('G', 'E', 'M'):
        optimizers[name].zero_grad(set_to_none=True)
    g_loss, g_logs = generator_loss(nets, batch, config)
    if not torch.isfinite(g_loss):
        raise FloatingPointError('Non-finite generator loss')
    g_loss.backward()
    for name in ('G', 'E', 'M'):
        optimizers[name].step()
    nets['D'].requires_grad_(True)
    return {k: float(v) for k, v in dict(d_loss=d_loss.detach(), g_loss=g_loss.detach(), **logs, **g_logs).items()}


def make_optimizers(nets, config):
    s = config['training']
    return {name: torch.optim.Adam(network.parameters(), lr=s['mapping_lr'] if name == 'M' else s['lr'],
                                    betas=tuple(s['betas']), weight_decay=s['weight_decay']) for name, network in nets.items()}


def main():
    p = argparse.ArgumentParser(description='Train Swin/AdaLIN/spectral multi-domain GAN on real images')
    p.add_argument('--config', default='configs/paper.yaml')
    p.add_argument('--data', required=True, help='Folder containing normal/, broken/, contamination/')
    p.add_argument('--out', default='runs/mdgan')
    p.add_argument('--resume')
    p.add_argument('--steps', type=int)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    config = load_config(args.config)
    state = read_checkpoint(args.resume) if args.resume else None
    if state:
        config = state['config']
    if args.steps is not None:
        config['training']['steps'] = args.steps
    s = config['training']
    seed_all(s['seed'])
    nets = build_models(config).to(args.device)
    ema = EMA(nets, s['ema_decay'])
    optimizers = make_optimizers(nets, config)
    start = 0
    if state:
        nets.load_state_dict(state['model'])
        ema.model.load_state_dict(state['ema'])
        for name, opt in optimizers.items():
            opt.load_state_dict(state['optimizers'][name])
        restore_rng(state['rng'])
        start = state['step']
    dataset = DomainDataset(args.data, config)
    loader = DataLoader(dataset, batch_size=s['batch_size'], num_workers=s['workers'])
    iterator = iter(loader)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    nets.train()
    for current in range(start + 1, s['steps'] + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = {k: v.to(args.device) for k, v in batch.items()}
        logs = step(nets, optimizers, batch, config)
        ema.update(nets)
        if current == 1 or current % s['log_every'] == 0:
            row = dict(step=current, **logs)
            print(json.dumps(row), flush=True)
            append_log(out / 'train.jsonl', row)
        if current % s['save_every'] == 0 or current == s['steps']:
            checkpoint(out / 'last.pt', model=nets.state_dict(), ema=ema.model.state_dict(),
                       optimizers={name: opt.state_dict() for name, opt in optimizers.items()},
                       config=config, step=current, rng=rng_state())


if __name__ == '__main__':
    main()
