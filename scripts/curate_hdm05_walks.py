"""Publish HDM05's representative bk clips and recover one longer straight take."""

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

GMR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GMR))
import numpy as np
from scripts import import_hdm05_walks as hdm05
from scripts import import_local_human_walks as common

ACTOR = 'bk'
FORWARD_KEY = 'HDM_bk_walk5Steps_contiguous_120'
FORWARD_A = 'HDM_bk_walk4StepsRstart_006_120'
FORWARD_B = 'HDM_bk_walk2StepsLstart_012_120'
SELECTION = {
    FORWARD_KEY: '前向直走 · 连续五步',
    'HDM_bk_walkBackwards4StepsRstart_006_120': '后退 · 四步',
    'HDM_bk_walkLeftCircle6StepsRstart_005_120': '向左弧线走 · 六步',
    'HDM_bk_walkRightCircle6StepsRstart_001_120': '向右弧线走 · 六步',
    'HDM_bk_turnLeft_003_120': '原地左转',
    'HDM_bk_turnRight_016_120': '原地右转',
    'HDM_bk_walkLeft3Steps_004_120': '向左侧移 · 不交叉',
    'HDM_bk_walkRightCrossFront3Steps_005_120': '向右侧移 · 前交叉',
}


def frame_data(row):
    path = hdm05.SOURCE / row['file']
    assert common.sha(path) == row['sha256']
    hierarchy, motion = path.read_bytes().split(b'MOTION', 1)
    lines = [line.strip() for line in motion.splitlines() if line.strip()]
    assert lines[0] == f"Frames: {row['frames']}".encode()
    assert lines[1] == b'Frame Time: 0.008333'
    frames = tuple(lines[2:])
    assert len(frames) == int(row['frames'])
    return hierarchy, frames


def contained_clips(rows):
    families = defaultdict(list)
    for row in rows:
        hierarchy, frames = frame_data(row)
        families[row['actor'], row['group'], hierarchy].append((row['file'], frames))
    contained = set()
    for family in families.values():
        for key, frames in family:
            for _, longer in family:
                if len(frames) >= len(longer):
                    continue
                if any(frames[0] == longer[i] and frames == longer[i:i+len(frames)]
                       for i in range(len(longer)-len(frames)+1)):
                    contained.add(key)
                    break
    return Counter(Path(key).stem.split('_')[1] for key in contained)


def reconstruct_forward(by_key):
    first, second = by_key[FORWARD_A], by_key[FORWARD_B]
    hierarchy, a = frame_data(first)
    hierarchy_b, b = frame_data(second)
    assert hierarchy == hierarchy_b
    overlap = max(n for n in range(30, min(len(a), len(b))) if a[-n:] == b[:n])
    restored = a + b[overlap:]
    assert overlap == 78 and len(restored) == 470
    path = hdm05.SOURCE / 'curated' / ACTOR / (FORWARD_KEY + '.bvh')
    path.parent.mkdir(parents=True, exist_ok=True)
    header = hierarchy + f'MOTION\nFrames: {len(restored)}\nFrame Time: 0.008333\n'.encode()
    payload = header + b'\n'.join(restored) + b'\n'
    path.write_bytes(payload)
    row = {**first, 'file': path.relative_to(hdm05.SOURCE).as_posix(),
           'frames': str(len(restored)), 'motion_class': 'walk5StepsContiguous',
           'sha256': hashlib.sha256(payload).hexdigest()}
    return row, {'components': [first['file'], second['file']], 'identical_overlap_frames': overlap,
                 'native_fps': 120, 'recovered_source_frames': len(restored)}


def main():
    rows = hdm05.jobs()
    by_key = {Path(row['file']).stem: row for row in rows}
    duplicates = contained_clips(rows)
    row, recovery = reconstruct_forward(by_key)
    hdm05.prepare(rows)
    forward = hdm05.solve(row, refine=True)
    print('Recovered forward:', forward['duration_s'], forward['tracking'])
    assert forward['tracking']['ankle_error_p95_m'] < .035
    assert forward['tracking']['root_xy_error_max_m'] < .075
    original_manifest = json.loads((hdm05.OUTPUT / 'retarget_manifest.json').read_text())
    originals = {item['key']: item for item in original_manifest['files']}
    items = [forward if key == FORWARD_KEY else originals[key] for key in SELECTION]
    assert all(item['actor'] == ACTOR for item in items)
    assert set(item['group'] for item in items) == set(hdm05.GROUPS)

    data = common.read_index()
    clips = data['index']['clips']
    archived = [c for c in clips if c.get('source_dataset') == 'HDM05' and not c.get('hdm05_derived')]
    assert len(archived) == 309
    prior = next((c for c in clips if c.get('local_walk_key') == FORWARD_KEY), None)
    id_ = prior['id'] if prior else len(clips)
    base_clip = next(c for c in archived if c['local_walk_key'] == FORWARD_A)
    clip = {
        **base_clip, 'id': id_, 'name': SELECTION[FORWARD_KEY],
        'path': f'HDM05/前向直走/{FORWARD_KEY}',
        'origin': forward['source_path'], 'source_path': forward['source_path'],
        'frames': forward['frames'], 'local_walk_key': FORWARD_KEY,
        'hdm05_derived': True, 'hdm05_recovery': recovery,
        'retarget_checks': forward['checks'], 'hdm05_tracking': forward['tracking'],
        'geometry_checks': forward['geometry_checks'],
    }
    backup = GMR / 'backups' / f'viewer_before_hdm05_curated_{datetime.now():%Y%m%d_%H%M%S}'
    for relative in ('data/index.js', 'index.html', 'README.txt'):
        destination = backup / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(common.VIEWER / relative, destination)
    with np.load(hdm05.pose_files(row)[0]) as z:
        q = z['qpos']
    assert q.shape == (forward['frames'], 38)
    packed = common.encode_frames(q)
    (common.VIEWER / f'data/clips/{id_}.js').write_text(
        f'__pvClip({id_},{len(q)},{json.dumps(packed)},null);\n'
    )
    if prior:
        clips[id_] = clip
    else:
        clips.append(clip)

    selection_path = hdm05.OUTPUT / 'curated_bk.json'
    common.write_json(selection_path, {
        'actor': ACTOR, 'actor_original_count': sum(x['actor'] == ACTOR for x in original_manifest['files']),
        'strict_containment_counts': dict(sorted(duplicates.items())), 'original_clips': len(archived),
        'selection': [{**item, 'title': SELECTION[item['key']]} for item in items],
        'continuous_forward_recovery': recovery, 'backup': str(backup),
    })
    revision = 'hdm05_bk_' + common.sha(selection_path)[:12]
    data['index']['local_walking']['hdm05_selection'] = {
        'actor': ACTOR, 'labels': SELECTION, 'start_clip': FORWARD_KEY,
        'archive_count': len(archived),
    }
    data['index']['local_walking']['hdm05_revision'] = revision
    index_path = common.VIEWER / 'data/index.js'
    temp = index_path.with_suffix('.js.pending')
    temp.write_text('window.__PV_DATA = ' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n')
    temp.replace(index_path)
    html = common.VIEWER / 'index.html'
    html.write_text(re.sub(r'(<script src="(?:data/index|offline|local-walking)\.js)(?:\?[^"]*)?(")',
                           lambda match: f'{match[1]}?v={revision}{match[2]}', html.read_text()))
    readme = common.VIEWER / 'README.txt'
    text = readme.read_text().split('\nHDM05 精选\n')[0]
    readme.write_text(text + (
        '\nHDM05 精选\n'
        'HDM05 筛选显示演员 bk 的八段精选。原始全集筛选可以查看此前的 309 段。\n'
        '连续前走由同一录制中重叠 78 帧的两个裁剪恢复，合计 470 个原始帧。\n'
        '精选清单及每段源文件见 data/local_walking/hdm05/curated_bk.json。\n'
    ))
    print(f'Selected {len(items)} clips ({sum(x["duration_s"] for x in items):.2f}s), archived {len(archived)}, contained {sum(duplicates.values())}.')


if __name__ == '__main__':
    main()
