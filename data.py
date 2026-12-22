import random
from pathlib import Path
import torch
from torch.utils.data import Dataset
from runtime import image_files, load_image


class DomainDataset(Dataset):
    """Sample domain FIRST with Eq. (17), then an image uniformly within it.

    Per-image weight 1/N would instead make domains uniform, which is a
    different distribution from the probability printed in the supplied paper.
    """
    def __init__(self, folder, config):
        self.config = config
        self.names = config['data']['domains']
        self.files = [image_files(Path(folder) / name) for name in self.names]
        if any(not files for files in self.files):
            raise ValueError('Every domain directory must contain real training images: ' + str(self.names))
        counts = torch.tensor([len(files) for files in self.files], dtype=torch.float)
        self.probabilities = counts.reciprocal() / counts.reciprocal().sum()
        self.length = sum(len(files) for files in self.files)
        source = config['data'].get('source_domain', 'normal')
        self.source = None if source == 'all' else self.names.index(source)

    def __len__(self):
        return self.length

    def _domain(self):
        return int(torch.multinomial(self.probabilities, 1))

    def _image(self, domain):
        return load_image(random.choice(self.files[domain]), self.config['model']['image_size'])

    def __getitem__(self, index):
        source = self._domain() if self.source is None else self.source
        target = self._domain()
        return dict(source=self._image(source), source_label=torch.tensor(source),
                    reference=self._image(target), reference2=self._image(target), target_label=torch.tensor(target))
