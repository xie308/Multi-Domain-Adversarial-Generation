"""Optional standard metrics; do not substitute smoke-test noise images for experiments."""
import argparse
import json
from pathlib import Path
import torch
from runtime import image_files, load_image


def main():
    p = argparse.ArgumentParser(description='FID/KID/IS with torch-fidelity; optional conditional LPIPS pairs')
    p.add_argument('--real', required=True, help='Held-out real images, flat directory')
    p.add_argument('--generated', required=True, help='Generated images, flat directory')
    p.add_argument('--out', default='generation_metrics.json')
    p.add_argument('--kid-subset', type=int, default=1000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--lpips-pairs', help='JSONL with image_a and image_b generated under the SAME layout/domain')
    args = p.parse_args()
    try:
        import torch_fidelity
    except ImportError as exc:
        raise SystemExit('Install requirements-metrics.txt in this environment first') from exc
    real, generated = Path(args.real).resolve(), Path(args.generated).resolve()
    nr, ng = len(image_files(real)), len(image_files(generated))
    if min(nr, ng) < 2 or args.kid_subset < 2:
        p.error('FID/KID require at least two images in each set')
    if any(p.parent != real for p in image_files(real)) or any(p.parent != generated for p in image_files(generated)):
        p.error('Use flat directories so the sample count matches torch-fidelity input traversal')
    result = torch_fidelity.calculate_metrics(input1=str(generated), input2=str(real), cuda=args.device == 'cuda',
                                              isc=True, fid=True, kid=True, kid_subset_size=min(args.kid_subset, nr, ng),
                                              isc_splits=min(10, max(1, ng // 2)), rng_seed=args.seed, verbose=True)
    if args.lpips_pairs:
        import lpips
        metric = lpips.LPIPS(net='alex').to(args.device).eval()
        manifest = Path(args.lpips_pairs).resolve()
        distances = []
        with torch.no_grad():
            for line in manifest.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():
                    continue
                pair = json.loads(line)
                a = load_image(manifest.parent / pair['image_a'], 256)[None].to(args.device)
                b = load_image(manifest.parent / pair['image_b'], 256)[None].to(args.device)
                distances.append(float(metric(a, b).mean()))
        if not distances:
            p.error('Empty LPIPS pair list')
        result['conditional_lpips_mean'] = sum(distances) / len(distances)
        result['lpips_pairs'] = len(distances)
    result.update(real_images=nr, generated_images=ng, seed=args.seed,
                  protocol='torch-fidelity InceptionV3 standard; LPIPS(AlexNet), if requested, uses explicit conditional pairs')
    Path(args.out).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
