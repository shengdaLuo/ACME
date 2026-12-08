"""ACME training and evaluation commands."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def options(mapping):
    result = []
    for key, value in mapping.items():
        flag = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            if value:
                result.append(flag)
        elif isinstance(value, list):
            result.extend([flag] + [str(v) for v in value])
        else:
            result.extend([flag, str(value)])
    return result

def main():
    parser = argparse.ArgumentParser(description='Train or evaluate ACME.')
    parser.add_argument('action', choices=['train', 'evaluate'])
    parser.add_argument('--config', required=True, help='JSON recipe; relative paths resolve from the current directory.')
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--output', required=True, help='Training project prefix or evaluation JSON file.')
    parser.add_argument('--dino-repo')
    parser.add_argument('--dino-weights')
    parser.add_argument('--checkpoint')
    parser.add_argument('--dry-run', action='store_true', help='Print command without loading torch or data.')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    task, train = config['task'], config['train']
    recipe = ROOT / 'acme' / 'recipes' / task
    common = {'data_path': str(Path(args.data_path).resolve())}
    if args.action == 'train':
        if not args.dino_repo or not args.dino_weights:
            parser.error('training requires --dino-repo and --dino-weights')
        if task in ('polyp', 'prostate'):
            script = recipe / 'dg_extensions' / 'train.py'
            extra = {'task': task}
        else:
            script = recipe / ('exp_fundus/train.py' if task == 'fundus' else 'train.py')
            extra = {}
        extra.update(train)
        extra.update(common)
        extra.update(project=str(Path(args.output).resolve()),
                     dino_repo=str(Path(args.dino_repo).resolve()),
                     dino_weights=str(Path(args.dino_weights).resolve()))
    else:
        if not args.checkpoint:
            parser.error('evaluation requires --checkpoint')
        extra = dict(common, output=str(Path(args.output).resolve()))
        checkpoint = str(Path(args.checkpoint).resolve())
        if task == 'fundus':
            script = recipe / 'exp_fundus' / 'evaluate.py'
            extra['checkpoint_a'] = checkpoint
        elif task == 'mscmr':
            script = recipe / 'evaluate.py'
            source = train['train_modality']
            extra.update(checkpoint=checkpoint, train_modality=source,
                         test_modality='LGE' if source == 'C0' else 'C0', component_counts=[1])
        elif task == 'prostate':
            script = ROOT / 'acme' / 'evaluate_prostate.py'
            extra.update(checkpoint=checkpoint)
        else:
            script = recipe / 'dg_extensions' / 'evaluate.py'
            extra.update(checkpoint=checkpoint, task=task)
    command = [sys.executable, str(script)] + options(extra)
    print(subprocess.list2cmdline(command) if sys.platform == 'win32' else shlex.join(command), flush=True)
    if args.dry_run:
        return
    if not Path(args.data_path).is_dir():
        parser.error('data directory does not exist: ' + args.data_path)
    if args.action == 'train':
        if not (Path(args.dino_repo) / 'vision_transformer.py').is_file():
            parser.error('--dino-repo must contain vision_transformer.py')
        if not Path(args.dino_weights).is_file():
            parser.error('DINO weight file does not exist')
    elif not Path(args.checkpoint).is_file():
        parser.error('segmentation checkpoint does not exist')
    Path(args.output).resolve().parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, cwd=recipe, check=True)
