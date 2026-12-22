"""Small shared utilities, copied into each independent deliverable."""
import copy
import json
import random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import yaml


def load_config(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_image(path, size):
    with Image.open(path) as image:
        image = image.convert('RGB').resize((size, size), Image.Resampling.BICUBIC)
        array = np.array(image, dtype=np.float32) / 127.5 - 1
    return torch.from_numpy(array).permute(2, 0, 1)


def save_image(tensor, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = ((tensor.detach().float().clamp(-1, 1).cpu().permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8)
    Image.fromarray(data).save(path)


class EMA:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        for name, p in self.model.named_parameters():
            p.lerp_(params[name].detach(), 1 - self.decay)
        for name, p in self.model.named_buffers():
            p.copy_(buffers[name])


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available() and state.get('cuda') is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def checkpoint(path, **content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(content, tmp)
    tmp.replace(path)


def read_checkpoint(path, device='cpu'):
    # Optimizer/RNG state is included. Load only checkpoints you trust.
    return torch.load(path, map_location=device, weights_only=False)


def append_log(path, values):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(values, ensure_ascii=False) + '\n')


def image_files(folder):
    root = Path(folder)
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'})
