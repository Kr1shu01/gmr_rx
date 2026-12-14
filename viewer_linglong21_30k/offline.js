// Data layer of the offline package (pack_offline.py): the page is opened from disk (file://),
// where fetch() and module scripts are blocked, so every piece of data is a classic <script>
// that hands a base64 string of gzip data to a callback here.
//   data/index.js        window.__PV_DATA = {index, model}
//   data/meshes.js       __pvMeshes({file: b64(gzip(float32 triangle vertices, 9 per triangle))})
//   data/clips/<id>.js   __pvClip(id, frames, b64 robot, b64 ref); each: gzip of
//                        float32 root xyz (3 x frames) then float16 quat + 31 joints (35 x frames), column-major
(() => {
  const REC = 38;
  const pending = new Map();
  let meshes = null;
  let meshWait = null;

  function script(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = src;
      s.onload = () => { s.remove(); resolve(); };
      s.onerror = () => reject(new Error(`读不到 ${src}`));
      document.head.appendChild(s);
    });
  }

  async function gunzip(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Response(stream).arrayBuffer();
  }

  const F16 = new Float32Array(65536);  // float16 bits -> value
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    F16[h] = e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
  }

  async function decodeFrames(b64, n) {
    if (!b64) return null;
    const buf = await gunzip(b64);
    const pos = new Float32Array(buf, 0, 3 * n);
    const rest = new Uint16Array(buf, 12 * n, 35 * n);
    const out = new Float32Array(n * REC);
    for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) out[i * REC + c] = pos[c * n + i];
    for (let c = 0; c < 35; c++) for (let i = 0; i < n; i++) out[i * REC + 3 + c] = F16[rest[c * n + i]];
    return out;
  }

  window.__pvClip = (id, n, robot, ref) => {
    pending.get(id)?.resolve({ n, robot, ref });
  };
  window.__pvMeshes = (m) => { meshes = m; };

  function clip(id) {
    if (!pending.has(id)) {
      let resolve;
      const p = new Promise((r) => { resolve = r; });
      p.resolve = resolve;
      pending.set(id, p);
      const meta = window.__PV_DATA?.index?.clips?.[id];
      const walking = window.__PV_DATA?.index?.local_walking;
      const rev = meta?.source_dataset === 'CMU 69' ? walking?.cmu69_revision
        : meta?.source_dataset === '100STYLE Neutral' ? walking?.style100_revision
        : meta?.source_dataset === 'HDM05' ? walking?.hdm05_revision : null;
      script(`data/clips/${id}.js${rev ? '?v=' + encodeURIComponent(rev) : ''}`).catch((e) => { pending.delete(id); p.resolve(Promise.reject(e)); });
    }
    return pending.get(id);
  }

  window.__PV_OFFLINE = {
    json(url) {
      if (url === 'api/index') return window.__PV_DATA.index;
      if (url.startsWith('models/')) return window.__PV_DATA.model;
      throw new Error(`离线包里没有 ${url}`);
    },
    async frames(url) {
      const [, , id, kind] = url.split('/');  // api/clip/<id>/<robot|ref>.bin
      const c = await clip(Number(id));
      return decodeFrames(kind.startsWith('robot') ? c.robot : c.ref, c.n);
    },
    async mesh(file) {
      if (!meshes) {
        meshWait ??= script('data/meshes.js');
        await meshWait;
      }
      return new Float32Array(await gunzip(meshes[file]));
    },
  };
})();
