import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm
from .swin import SwinBlock


class AdaLIN(nn.Module):
    """Eqs. (4)-(6): style-dependent SCALAR rho, global LN, channel-wise IN."""
    def __init__(self, channels, style_dim, hybrid=True):
        super().__init__()
        self.affine = nn.Linear(style_dim, 2 * channels)
        self.rho = nn.Linear(style_dim, 1)
        self.hybrid = hybrid
        nn.init.zeros_(self.affine.bias)
        with torch.no_grad():
            self.affine.bias[:channels].fill_(1)

    def forward(self, x, style):
        mean_in = x.mean((2, 3), keepdim=True)
        mean_ln = x.mean((1, 2, 3), keepdim=True)
        # sqrt(var)+eps follows the supplied formula exactly.
        fi = (x - mean_in) / (x.var((2, 3), unbiased=False, keepdim=True).clamp_min(1e-12).sqrt() + 1e-5)
        fl = (x - mean_ln) / (x.var((1, 2, 3), unbiased=False, keepdim=True).clamp_min(1e-12).sqrt() + 1e-5)
        rho = self.rho(style).sigmoid()[..., None, None] if self.hybrid else 1.
        gamma, beta = self.affine(style).chunk(2, -1)
        return gamma[..., None, None] * (rho * fi + (1 - rho) * fl) + beta[..., None, None]


class EncoderBlock(nn.Module):
    def __init__(self, cin, cout, normalize=True, use_spectral=False):
        super().__init__()
        wrap = spectral_norm if use_spectral else (lambda x: x)
        self.norm1 = nn.InstanceNorm2d(cin, affine=True) if normalize else nn.Identity()
        self.norm2 = nn.InstanceNorm2d(cout, affine=True) if normalize else nn.Identity()
        self.conv1 = wrap(nn.Conv2d(cin, cout, 3, padding=1))
        self.conv2 = wrap(nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = wrap(nn.Conv2d(cin, cout, 1, bias=False)) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.leaky_relu(self.norm1(x), .2))
        h = self.conv2(F.leaky_relu(self.norm2(h), .2))
        return (F.avg_pool2d(h, 2) + F.avg_pool2d(self.skip(x), 2)) / math.sqrt(2)


class StyledBlock(nn.Module):
    def __init__(self, cin, cout, style_dim, upsample=False, hybrid=True):
        super().__init__()
        self.n1, self.n2 = AdaLIN(cin, style_dim, hybrid), AdaLIN(cout, style_dim, hybrid)
        self.c1, self.c2 = nn.Conv2d(cin, cout, 3, padding=1), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.upsample = upsample

    def forward(self, x, s):
        h = F.leaky_relu(self.n1(x, s), .2)
        if self.upsample:
            h, x = F.interpolate(h, scale_factor=2, mode='nearest'), F.interpolate(x, scale_factor=2, mode='nearest')
        h = self.c1(h)
        h = self.c2(F.leaky_relu(self.n2(h, s), .2))
        return (h + self.skip(x)) / math.sqrt(2)


class PreActivationLocal(nn.Module):
    """Figure 2: BN-ReLU-Conv-BN-ReLU-Conv and a 1x1 shortcut."""
    def __init__(self, channels):
        super().__init__()
        self.path = nn.Sequential(nn.BatchNorm2d(channels), nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1),
                                  nn.BatchNorm2d(channels), nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1))
        self.skip = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return self.skip(x) + self.path(x)


class HybridBottleneck(nn.Module):
    def __init__(self, channels, style_dim, heads, window, shifted, use_swin, use_adalin):
        super().__init__()
        self.swin = SwinBlock(channels, heads, window, shifted) if use_swin else nn.Identity()
        self.local = PreActivationLocal(channels)
        self.norm = nn.LayerNorm(channels)
        self.style = AdaLIN(channels, style_dim, use_adalin)

    def forward(self, x, style):
        h = self.swin(x) + self.local(x)
        h = self.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.style(h, style)


class Generator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        base, maximum, down = cfg['base_channels'], cfg['max_channels'], cfg['downsamples']
        self.image_size = cfg['image_size']
        self.stem = nn.Conv2d(3, base, 3, padding=1)
        self.encoder, self.decoder = nn.ModuleList(), nn.ModuleList()
        channels = [base]
        for _ in range(down):
            channels.append(min(channels[-1] * 2, maximum))
            self.encoder.append(EncoderBlock(channels[-2], channels[-1]))
        c = channels[-1]
        self.bottleneck = nn.ModuleList(HybridBottleneck(c, cfg['style_dim'], cfg['heads'], cfg['window_size'], bool(i % 2),
                                                        cfg['use_swin'], cfg['use_adalin']) for i in range(cfg['bottleneck_blocks']))
        for cin, cout in zip(reversed(channels[1:]), reversed(channels[:-1])):
            self.decoder.append(StyledBlock(cin, cout, cfg['style_dim'], True, cfg['use_adalin']))
        self.output = nn.Sequential(nn.InstanceNorm2d(base, affine=True), nn.LeakyReLU(.2), nn.Conv2d(base, 3, 1), nn.Tanh())

    def forward(self, x, style):
        h = self.stem(x)
        for layer in self.encoder:
            h = layer(h)
        for layer in self.bottleneck:
            h = layer(h, style)
        for layer in self.decoder:
            h = layer(h, style)
        return self.output(h)


class DomainHead(nn.Module):
    def __init__(self, input_dim, output_dim, domains):
        super().__init__()
        self.heads = nn.ModuleList(nn.Linear(input_dim, output_dim) for _ in range(domains))

    def forward(self, x, labels):
        values = torch.stack([layer(x) for layer in self.heads], 1)
        return values[torch.arange(len(x), device=x.device), labels]


class StyleEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg['base_channels']
        layers = [spectral_norm(nn.Conv2d(3, c, 3, padding=1))]
        for _ in range(cfg['downsamples']):
            cout = min(c * 2, cfg['max_channels'])
            layers.append(EncoderBlock(c, cout, normalize=False, use_spectral=True))
            c = cout
        self.features = nn.Sequential(*layers, nn.LeakyReLU(.2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = DomainHead(c, cfg['style_dim'], cfg['num_domains'])

    def forward(self, x, labels):
        return self.head(self.features(x), labels)


class MappingNetwork(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg['mapping_width']
        layers = [nn.Linear(cfg['latent_dim'], width), nn.ReLU()]
        for _ in range(3):
            layers += [nn.Linear(width, width), nn.ReLU()]
        self.shared = nn.Sequential(*layers)
        self.head = DomainHead(width, cfg['style_dim'], cfg['num_domains'])

    def forward(self, z, labels):
        return self.head(self.shared(z), labels)


class SpectralBranch(nn.Module):
    def __init__(self, channels, scales=(1, 2, 4), bands=(.15, .35)):
        super().__init__()
        self.scales, self.bands = scales, bands
        self.weights = nn.Parameter(torch.zeros(3))
        self.filters = nn.ModuleList(nn.Conv2d(1, channels, 1) for _ in range(3))
        self.mix = nn.Conv2d(channels * len(scales), channels, 1)
        self.residual = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.LeakyReLU(.2),
                                       nn.Conv2d(channels, channels, 3, padding=1), nn.LeakyReLU(.2), nn.Conv2d(channels, channels, 1))

    def forward(self, image):
        # Full FFT stays differentiable. Grayscale + log magnitude is an explicit
        # completion of the complex-valued operator omitted by the manuscript.
        with torch.autocast(device_type=image.device.type, enabled=False):
            gray = (image.float() * image.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
            outputs = []
            for scale in self.scales:
                x = F.avg_pool2d(gray, scale) if scale != 1 else gray
                h, w = x.shape[-2:]
                fft = torch.fft.fftshift(torch.fft.fft2(x, norm='ortho'), dim=(-2, -1))
                # eps inside sqrt avoids an undefined derivative at zero magnitude.
                amplitude = torch.log1p((fft.real.square() + fft.imag.square() + 1e-12).sqrt())
                fy, fx = torch.meshgrid(torch.fft.fftshift(torch.fft.fftfreq(h, device=x.device)),
                                         torch.fft.fftshift(torch.fft.fftfreq(w, device=x.device)), indexing='ij')
                radius = (fx.square() + fy.square()).sqrt()
                masks = [radius < self.bands[0], (radius >= self.bands[0]) & (radius < self.bands[1]), radius >= self.bands[1]]
                bands = [weight * layer(amplitude * mask) for weight, layer, mask in zip(self.weights.softmax(0), self.filters, masks)]
                fused = F.leaky_relu(sum(bands), .2)
                outputs.append(F.adaptive_avg_pool2d(fused, (16, 16)))
            feature = self.mix(torch.cat(outputs, 1))
            feature = F.leaky_relu(feature + self.residual(feature), .2)
            return feature.mean((2, 3))


class Discriminator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg['base_channels']
        layers = [nn.Conv2d(3, c, 3, padding=1)]
        for _ in range(cfg['downsamples']):
            cout = min(c * 2, cfg['max_channels'])
            layers.append(EncoderBlock(c, cout, normalize=False))
            c = cout
        self.spatial = nn.Sequential(*layers, nn.LeakyReLU(.2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.spectral = SpectralBranch(cfg['spectral_channels'], tuple(cfg['fft_scales']), tuple(cfg['frequency_bands']))
        self.use_spectral = cfg['use_spectral']
        dim = c + cfg['spectral_channels'] if self.use_spectral else c
        # Domain-conditioned critics supply the missing explicit target-domain
        # supervision while retaining a separate classification-logit output.
        self.critic = nn.Linear(dim, cfg['num_domains'])
        self.domain_classifier = nn.Linear(dim, cfg['num_domains'])

    def forward(self, image, labels):
        spatial = self.spatial(image)
        frequency = self.spectral(image) if self.use_spectral else spatial.new_zeros(len(image), 0)
        features = torch.cat([spatial, frequency], 1)
        critics = self.critic(features)
        selected = critics[torch.arange(len(image), device=image.device), labels]
        return selected, self.domain_classifier(features), frequency


def build_models(config):
    cfg = config['model']
    if cfg['image_size'] % (2 ** cfg['downsamples']):
        raise ValueError('Image size must be divisible by 2**downsamples')
    return nn.ModuleDict(dict(G=Generator(cfg), E=StyleEncoder(cfg), M=MappingNetwork(cfg), D=Discriminator(cfg)))
