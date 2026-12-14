"""Download five original Neutral BVHs and trim metadata from the author's links."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

DEST=Path(__file__).resolve().parents[1]/'dataset/100STYLE/Neutral'
FILES={
    'Neutral_FW.bvh':'1-TqZdIJvpr-QVvAmYJREUZkuAgpAQSfd',
    'Neutral_BW.bvh':'1pmJ3GAceoi04kCmXsHvC56TJzKDEHh02',
    'Neutral_SW.bvh':'1HzUccloKCjQgpObQ0ZXTEDW7-RllNwHX',
    'Neutral_ID.bvh':'1Vnz5wnFmOztNzaSBHjSt9v6y0pl0FK8X',
    'Neutral_TR1.bvh':'1AnK7HGtuQR4aSVkyWKnZObgapd41KE1N',
    'Frame_Cuts.csv':'1d0VM8k4UjA4dDmaviuZMjAf-WQNLUwnZ',
    'Dataset_List.csv':'19b1zCGOI1ouVhx__GFU5OF0Q2_DN5mnS',
}


def download(pair):
    name,identifier=pair
    url='https://drive.usercontent.google.com/download?export=download&id='+identifier
    path=DEST/name
    if not path.exists():
        partial=path.with_suffix(path.suffix+'.partial')
        subprocess.run(['curl','-fkLsS','--retry','2','--max-time','180',url,'-o',str(partial)],check=True)
        preview=partial.read_text()[:2000]
        assert ('HIERARCHY' in preview if name.endswith('.bvh') else '<html' not in preview.lower()),name
        partial.replace(path)
    print(name,path.stat().st_size,flush=True)
    return {'name':name,'url':url,'path':str(path),'bytes':path.stat().st_size,
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(download,FILES.items()))
    (DEST/'download_manifest.json').write_text(json.dumps({
        'source':'https://www.ianxmason.com/100style/','credit':'The 100STYLE Dataset - Ian Mason',
        'license':'CC BY 4.0','fps':60,'files':results},indent=2)+'\n')
