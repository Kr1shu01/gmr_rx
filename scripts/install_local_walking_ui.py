"""Add reference-only walking filters to the existing bundled offline viewer."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'linglong21_30k_viewer'


def replace_once(text, old, new):
    if new in text:
        return text
    if text.count(old) != 1:
        raise RuntimeError(f'Expected exactly one bundle anchor: {old[:80]}')
    return text.replace(old, new, 1)


def main():
    path = ROOT / 'app.js'
    text = path.read_text()
    text = replace_once(text,
        'function Dc(){let i=',
        'function Dc(){let walkingFilters=window.__PV_LOCAL_WALKING?.filters()??[];let i=')
    text = replace_once(text,
        'return U.issues?["\\u5168\\u90E8",...ro.map(t=>t.label),Cc,hs]',
        'return U.issues?["\\u5168\\u90E8",...walkingFilters,...ro.map(t=>t.label),Cc,hs]')
    text = replace_once(text,
        'function Uc(i,t){return ',
        'function Uc(i,t){let walkingMatch=window.__PV_LOCAL_WALKING?.match(i,t);if(walkingMatch!==undefined)return walkingMatch;return ')
    text = replace_once(text,
        'function xg(i){if(U.issues',
        'function xg(i){let walkingRow=window.__PV_LOCAL_WALKING?.row(i);if(walkingRow)return walkingRow;if(U.issues')
    text = replace_once(text,
        'function mg(i){if(U.issues',
        'function mg(i){if(window.__PV_LOCAL_WALKING?.decorate(i))return;if(U.issues')
    text = replace_once(text,
        '+(e.passed?"":" fell"),t.innerHTML=xg(e)',
        '+(e.reference_only?" reference":e.passed?"":" fell"),t.innerHTML=xg(e)')
    text = replace_once(text,
        'e=U.ghost&&U.side?-t*Mr/2:0,n=U.ghost&&U.side?i*Mr/2:0',
        'e=U.ghost&&U.side&&U.ref?-t*Mr/2:0,n=U.ghost&&U.side&&U.ref?i*Mr/2:0')
    text = replace_once(text,
        '}so(),cs(),Tr(),vr(1,',
        '}window.__PV_LOCAL_WALKING?.ready(t);if(window.__PV_LOCAL_WALKING?.defaultFilter(new URLSearchParams(location.search))){U.filter=window.__PV_LOCAL_WALKING.filterName;U.sort="index";mt("sort").value="index";}so(),cs(),Tr(),vr(1,')
    text = replace_once(text,
        'let l=a.get("clip"),c=co()[0]?.id??0;',
        'let l=a.get("clip"),c=window.__PV_LOCAL_WALKING?.defaultClip(a,U.clips)??(co()[0]?.id??0);')
    # Search the source paths as promised by the sidebar placeholder.
    text = replace_once(text,
        'i.root.quaternion.set(t[e+4],t[e+5],t[e+6],t[e+3]);for(let r of i.bodies)',
        'i.root.quaternion.set(t[e+4],t[e+5],t[e+6],t[e+3]).normalize();for(let r of i.bodies)')
    text = replace_once(text,
        '(!i||e.path.toLowerCase().includes(i))',
        '(!i||[e.path,e.source_path??"",e.source_dataset??""].join(" ").toLowerCase().includes(i))')
    path.write_text(text)
    offline = ROOT / 'offline.js'
    text = offline.read_text()
    text = replace_once(text,
        'async function decodeFrames(b64, n) {\n    const buf',
        'async function decodeFrames(b64, n) {\n    if (!b64) return null;\n    const buf')
    offline.write_text(text)
    html = ROOT / 'index.html'
    text = html.read_text()
    if 'src="local-walking.js' not in text:
        anchor = '<script src="app.js"></script>'
        assert text.count(anchor) == 1
        text = text.replace(anchor, '<script src="local-walking.js"></script>\n' + anchor)
    html.write_text(text)
    style = ROOT / 'styles.css'
    text = style.read_text()
    if '/* local-human-walking */' not in text:
        text += '''\n/* local-human-walking */
.badge.local-reference { color: #8bd5ef; border-color: #426c83; background: #1a303d; }
.clip-item.reference .local-reference-label { color: #7cbcd4; }
.transport button:disabled { opacity: .4; cursor: default; }
'''
    style.write_text(text)
    index_text = (ROOT / 'data/index.js').read_text()
    data = json.JSONDecoder().raw_decode(index_text[index_text.index('{'):])[0]
    total = data['index']['local_walking']['total_walking_clips']
    readme = ROOT / 'README.txt'
    text = readme.read_text(encoding='utf-8-sig')
    marker = '\n真人行走资料（2026-12-09）'
    if marker in text:
        text = text[:text.index(marker)]
    text += f'''\n真人行走资料（2026-12-09）
默认进入“真人行走”，共 {total} 条：12 条原有 LAFAN1 回放，加 31 条本地真人动捕重定向参考。
游戏 FBX 全部排除。Motion Matching 的 LAFAN1 派生数据、重复 BVH 和转换副本去重。
新动作标为“重定向参考”，尚未运行 30k 策略；原有 480 条策略回放仍保留。
使用“全部”返回完整库，使用 LAFAN1 / Bao / Xing / Xsens 分类筛选；空格播放暂停，左右逐帧，上下切换。
数据清单与筛选依据：data/local_walking/catalog.json。
新增重定向数据：data/local_walking/motions/*.npz。
'''
    readme.write_text(text)
    print(f'Installed local walking UI: {total} walking entries; reference-only clips are labelled separately.')


if __name__ == '__main__':
    main()
