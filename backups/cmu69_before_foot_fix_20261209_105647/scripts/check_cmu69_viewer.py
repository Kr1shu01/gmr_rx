"""Check provenance, locked joints, frame packing, IDs, and previous clip hashes."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys

GMR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GMR))
import numpy as np
from scripts import import_local_human_walks as common
from scripts.download_cmu69_walks import NUMBERS


def main():
    data = common.read_index()
    clips = data['index']['clips']
    cmu = [c for c in clips if c.get('source_dataset') == 'CMU 69']
    assert len(cmu) == 37
    assert [c['id'] for c in clips] == list(range(len(clips)))
    assert len({c['local_walk_key'] for c in cmu}) == 37
    assert data['index']['summary']['clips'] == 448
    assert data['index']['summary']['passed'] == 448
    manifest = json.loads((GMR / 'dataset/cmu_official/69/download_manifest.json').read_text())
    assert manifest['selected_motion_count'] == 37
    for f in manifest['files']:
        assert common.sha(f['file']) == f['sha256']
    snapshot = Path('/tmp/pre_cmu69_clip_sha256.json')
    preserved = 0
    if snapshot.exists():
        for name, digest in json.loads(snapshot.read_text()).items():
            assert common.sha(common.VIEWER / 'data/clips' / name) == digest, name
            preserved += 1
    max_error = 0.
    metadata = []
    for number, clip in zip(NUMBERS, cmu):
        assert clip['local_walk_key'] == f'cmu69_{number:02d}'
        assert clip['reference_only'] and clip['passed'] is None
        assert clip['fell_at'] is None and clip['contact'] is None
        saved_path = common.DATA / 'motions' / f'cmu69_{number:02d}.npz'
        item = json.loads(saved_path.with_suffix('.json').read_text())
        assert item['converter_version'] == 4
        assert item['source_sha256'] == common.sha(clip['source_path'])
        assert item['motion_sha256'] == common.sha(saved_path)
        with np.load(saved_path) as saved:
            q = saved['qpos']
            names = list(saved['joint_names'])
            assert q.shape == (clip['frames'], 38)
            assert np.isfinite(q).all()
            assert float(saved['fps']) == clip['fps'] == 40
            assert saved['active_qpos'].shape == (len(q), 30)
            for i, name in enumerate(names):
                if name.startswith('head_') or '_wrist_' in name:
                    assert np.max(np.abs(q[:, 7+i])) == 0, name
            np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-8)
            packed = (common.VIEWER / 'data/clips' / f"{clip['id']}.js").read_text()
            identifier, count, encoded, reference = json.loads('[' + packed[packed.index('(')+1:packed.rindex(')')] + ']')
            assert identifier == clip['id'] and count == len(q) and reference is None
            raw = gzip.decompress(base64.b64decode(encoded))
            assert len(raw) == len(q) * (3*4 + 35*2)
            restored = np.column_stack((np.frombuffer(raw[:12*count], '<f4').reshape(3,count).T,
                                       np.frombuffer(raw[12*count:], '<f2').reshape(35,count).T))
            error = np.max(np.abs(restored - q))
            assert error < .0021
            max_error = max(max_error, float(error))
        assert clip['frames'] == (item['source_checks']['frames'] + 2)//3
        assert item['checks']['joint_limit_violation_rad'] < 1e-5
        metadata.append(item)
    report = {'cmu_clips': len(cmu), 'total_viewer_clips': len(clips),
              'human_walking_clips': sum(bool(c.get('human_walking')) for c in clips),
              'cmu_duration_minutes': sum(c['duration_s'] for c in metadata)/60,
              'previous_clips_verified_unchanged': preserved,
              'max_packing_error': max_error,
              'max_joint_step_rad': max(c['checks']['max_joint_step_rad'] for c in metadata),
              'lowest_foot_collision_z_m': min(c['checks']['lowest_foot_collision_z_m'] for c in metadata),
              'head_and_wrists_locked': True, 'all_within_joint_limits': True}
    common.write_json(common.DATA / 'cmu69_validation.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
