"""Download only the 37 user-selected CMU Subject 69 captures (no crawling)."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1] / 'dataset/cmu_official/69'
NUMBERS = [*range(1, 13), *range(16, 20), *range(30, 51)]


def download(name):
    path = ROOT / name
    url = 'https://mocap.cs.cmu.edu/subjects/69/' + name
    if not path.exists():
        temporary = path.with_suffix(path.suffix + '.partial')
        # This old public-data host has an incomplete certificate chain. This
        # exception is per request; downloaded files are data, never executable.
        subprocess.run(['curl', '-fkLsS', '--retry', '3', '--max-time', '90',
                        url, '-o', str(temporary)], check=True)
        text = temporary.read_text()
        assert ':bonedata' in text if name.endswith('.asf') else ':DEGREES' in text
        temporary.replace(path)
    return {'file': str(path), 'url': url, 'bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


if __name__ == '__main__':
    ROOT.mkdir(parents=True, exist_ok=True)
    files = ['69.asf'] + [f'69_{i:02d}.amc' for i in NUMBERS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(download, files))
    (ROOT / 'download_manifest.json').write_text(json.dumps({
        'source': 'CMU Graphics Lab Motion Capture Database',
        'catalog': 'https://mocap.cs.cmu.edu/search.php',
        'fps': 120, 'selected_motion_count': len(NUMBERS), 'files': results,
    }, indent=2) + '\n')
    print(f'Downloaded {len(NUMBERS)} motions and one skeleton to {ROOT}', flush=True)
