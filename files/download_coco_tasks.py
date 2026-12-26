"""Download the pinned CVPR2019 COCO-Tasks annotations; verify Git-LFS hashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

COMMIT = '00d48feea999f109901fa74e5d4554f2fce9455a'
REPOSITORY = 'coco-tasks/dataset'


def download_file(root, relative):
    raw = f'https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{relative}'
    content = urllib.request.urlopen(raw, timeout=120).read()
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if content.startswith(b'version https://git-lfs.github.com/spec/v1'):
        lines = content.decode().splitlines()
        expected = next(x.split('sha256:')[1] for x in lines if x.startswith('oid '))
        size = int(next(x.split()[1] for x in lines if x.startswith('size ')))
        if target.exists() and target.stat().st_size == size and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            return relative, expected
        url = f'https://media.githubusercontent.com/media/{REPOSITORY}/{COMMIT}/{relative}'
        content = urllib.request.urlopen(url, timeout=180).read()
        if len(content) != size or hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {relative}')
    else:
        expected = hashlib.sha256(content).hexdigest()
    if relative.endswith('.json'):
        json.loads(content)  # Reject LFS pointers/HTML before publishing.
    temp = target.with_suffix(target.suffix + '.partial')
    temp.write_bytes(content)
    temp.replace(target)
    print(f'Downloaded {relative} ({len(content):,} bytes)', flush=True)
    return relative, expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data/coco_tasks')
    args = parser.parse_args()
    root = Path(args.output)
    files = [f'annotations/task_{tid}_{split}.json' for tid in range(1, 15) for split in ('train', 'test')]
    files += ['README.md', 'LICENSE']
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(pool.map(lambda name: download_file(root, name), files))
    (root / 'source.json').write_text(json.dumps({'repository': REPOSITORY, 'commit': COMMIT, 'sha256': hashes}, indent=2))
    print('Official annotations downloaded and verified.')


if __name__ == '__main__':
    main()
