// Load exported files. Binary files hold several arrays; scene.json says where each one is.
// Adapted from pi4's viewer (static-demo-data.js).
const TYPES = {'<f4': Float32Array, '|u1': Uint8Array};

async function get(url, signal) {
  const response = await fetch(url, {signal});
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response;
}

export const listScenes = async () => (await get('scenes.json')).json();

export class SceneFiles {
  constructor(path) {
    this.root = `data/${path.split('/').map(encodeURIComponent).join('/')}/`;
    this.abort = new AbortController();
  }

  url(file) { return this.root + file; }

  async json(file) { return (await get(this.url(file), this.abort.signal)).json(); }

  /** {name: typed array}, each with a `shape`. */
  async bundle(description) {
    const buffer = await (await get(this.url(description.file), this.abort.signal)).arrayBuffer();
    if (buffer.byteLength !== description.bytes) throw new Error(`${description.file}: wrong size, export it again`);
    return Object.fromEntries(Object.entries(description.arrays).map(([name, field]) => {
      const count = field.shape.reduce((total, size) => total * size, 1);
      const array = new TYPES[field.dtype](buffer, field.offset, count);
      array.shape = field.shape;
      return [name, array];
    }));
  }

  dispose() { this.abort.abort(); }
}
