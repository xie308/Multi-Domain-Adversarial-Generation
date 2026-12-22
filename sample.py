import argparse
import json
from pathlib import Path
import torch
from mdgan.models import build_models
from runtime import read_checkpoint, load_image, save_image, image_files, seed_all


def main():
    p = argparse.ArgumentParser(description='Translate source images using a latent style or reference image')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--source', required=True, help='Image file or folder')
    p.add_argument('--domain', required=True, help='normal / broken / contamination')
    p.add_argument('--reference', help='Optional image from the chosen target domain')
    p.add_argument('--count', type=int, default=1, help='Number of variants per source; reference mode produces one')
    p.add_argument('--out', default='samples')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    seed_all(args.seed)
    state = read_checkpoint(args.checkpoint)
    config = state['config']
    nets = build_models(config).to(args.device).eval()
    nets.load_state_dict(state['ema'])
    target_id = config['data']['domains'].index(args.domain)
    label = torch.tensor([target_id], device=args.device)
    size = config['model']['image_size']
    source = Path(args.source)
    files = [source] if source.is_file() else image_files(source)
    if not files or args.count < 1:
        p.error('Provide at least one source image and --count >= 1')
    if args.reference and args.count != 1:
        p.error('Reference style is fixed: use --count 1 or omit --reference for latent diversity')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), open(out / 'metadata.jsonl', 'w', encoding='utf-8') as f:
        for index, file in enumerate(files):
            x = load_image(file, size)[None].to(args.device)
            for j in range(args.count):
                if args.reference:
                    style = nets['E'](load_image(args.reference, size)[None].to(args.device), label)
                else:
                    style = nets['M'](torch.randn(1, config['model']['latent_dim'], device=args.device), label)
                generated = nets['G'](x, style)
                name = 'images/%06d_%03d.png' % (index, j)
                save_image(generated[0], out / name)
                f.write(json.dumps(dict(image=name, source=str(file.resolve()), domain=args.domain, synthetic=True,
                                        annotation_status='bounding_boxes_required', seed=args.seed, variant=j)) + '\n')
    print('Images saved to %s; annotate defects before using them in a detection dataset.' % out)


if __name__ == '__main__':
    main()
