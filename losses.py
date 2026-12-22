import torch
from torch.nn import functional as F


def gradient_penalty(score, image):
    gradient = torch.autograd.grad(score.sum(), image, create_graph=True, retain_graph=True)[0]
    return gradient.flatten(1).square().sum(1).mean()


def discriminator_loss(nets, batch, config):
    s, cfg = config['training'], config['model']
    source, reference, target = batch['source'], batch['reference'], batch['target_label']
    with torch.no_grad():
        z = torch.randn(len(source), cfg['latent_dim'], device=source.device)
        fake_z = nets['G'](source, nets['M'](z, target))
        fake_ref = nets['G'](source, nets['E'](reference, target))
    real = reference.detach().requires_grad_(s['r1_weight'] > 0)
    real_score, real_cls, _ = nets['D'](real, target)
    fake_score = sum(nets['D'](fake, target)[0].mean() for fake in (fake_z, fake_ref)) / 2
    adversarial = fake_score - real_score.mean()
    gp = source.new_zeros(())
    if s['gp_eta'] > 0:
        for fake in (fake_z, fake_ref):
            coefficient = torch.rand(len(source), 1, 1, 1, device=source.device)
            interpolated = (coefficient * reference + (1 - coefficient) * fake).detach().requires_grad_(True)
            score = nets['D'](interpolated, target)[0]
            # Eq. (11) prints ||grad||^2, without (||grad||-1)^2.
            gp = gp + .5 * gradient_penalty(score, interpolated) / 2
    r1 = .5 * gradient_penalty(real_score, real) if s['r1_weight'] > 0 else source.new_zeros(())
    cls = F.cross_entropy(real_cls, target)
    loss = adversarial + s['gp_eta'] * gp + s['r1_weight'] * r1 + s['lambda_classification'] * cls
    return loss, dict(d_adv=adversarial.detach(), gp=gp.detach(), r1=r1.detach(), domain_ce=cls.detach())


def generator_loss(nets, batch, config):
    s, cfg = config['training'], config['model']
    source, target = batch['source'], batch['target_label']
    source_style = nets['E'](source, batch['source_label'])
    with torch.no_grad():
        reference_frequency = nets['D'](batch['reference'], target)[2]
    losses, logs = [], {}
    for mode in ('latent', 'reference'):
        if mode == 'latent':
            z1, z2 = [torch.randn(len(source), cfg['latent_dim'], device=source.device) for _ in range(2)]
            style, style2 = nets['M'](z1, target), nets['M'](z2, target)
        else:
            style = nets['E'](batch['reference'], target)
            style2 = nets['E'](batch['reference2'], target)
        fake = nets['G'](source, style)
        # One-sided diversity gradient follows the StarGAN v2 optimization convention.
        with torch.no_grad():
            fake2 = nets['G'](source, style2)
        score, domain_logits, frequency = nets['D'](fake, target)
        adversarial = -score.mean()
        style_loss = F.l1_loss(nets['E'](fake, target), style)
        diversity = F.l1_loss(fake, fake2)
        reconstruction = nets['G'](fake, source_style)
        cycle = F.l1_loss(reconstruction, source)
        spectral = (frequency - reference_frequency).square().mean() if frequency.numel() else fake.new_zeros(())
        classification = F.cross_entropy(domain_logits, target)
        loss = (adversarial + s['lambda_style'] * style_loss + s['diversity_sign'] * s['lambda_diversity'] * diversity
                + s['lambda_cycle'] * cycle + s['lambda_spectral'] * spectral + s['lambda_classification'] * classification)
        losses.append(loss)
        for k, value in dict(g_adv=adversarial, style=style_loss, diversity=diversity, cycle=cycle, spectral=spectral).items():
            logs[k] = logs.get(k, 0) + value.detach() / 2
    return sum(losses) / 2, logs
