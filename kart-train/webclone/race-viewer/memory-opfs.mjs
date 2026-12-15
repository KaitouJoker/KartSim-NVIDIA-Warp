// In-memory OPFS fallback for non-secure contexts (e.g. tablets/mobile accessing
// the training panel over LAN via http://<LAN-IP>:8890 where browsers disable
// navigator.storage.getDirectory()).

function toBytes(chunk) {
  if (chunk instanceof Uint8Array) return chunk;
  if (ArrayBuffer.isView(chunk)) {
    return new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength);
  }
  if (chunk instanceof ArrayBuffer) return new Uint8Array(chunk);
  if (typeof chunk === 'string') return new TextEncoder().encode(chunk);
  throw new TypeError('Unsupported chunk type for in-memory OPFS writable');
}

function notFoundError(kind, name) {
  return new DOMException(`${kind} not found: ${name}`, 'NotFoundError');
}

class MemoryFileHandle {
  constructor(entry) {
    this._entry = entry;
  }

  async getFile() {
    return new Blob([this._entry.data]);
  }

  async createWritable(options = {}) {
    const entry = this._entry;
    let buffer = options.keepExistingData ? new Uint8Array(entry.data) : new Uint8Array(0);
    let position = 0;
    let closed = false;

    const ensureCapacity = required => {
      if (required <= buffer.byteLength) return;
      const grown = new Uint8Array(required);
      grown.set(buffer, 0);
      buffer = grown;
    };

    return {
      async seek(nextPosition) {
        if (closed) throw new Error('Writable stream is closed');
        position = Math.max(0, Number(nextPosition) || 0);
      },
      async write(chunk) {
        if (closed) throw new Error('Writable stream is closed');
        const bytes = chunk instanceof Blob ? new Uint8Array(await chunk.arrayBuffer()) : toBytes(chunk);
        ensureCapacity(position + bytes.byteLength);
        buffer.set(bytes, position);
        position += bytes.byteLength;
      },
      async close() {
        if (closed) return;
        closed = true;
        entry.data = buffer;
      },
      async abort() {
        closed = true;
      },
    };
  }
}

class MemoryDirectoryHandle {
  constructor() {
    this._dirs = new Map();
    this._files = new Map();
  }

  async getDirectoryHandle(name, options = {}) {
    let dir = this._dirs.get(name);
    if (!dir) {
      if (!options.create) throw notFoundError('Directory', name);
      dir = new MemoryDirectoryHandle();
      this._dirs.set(name, dir);
    }
    return dir;
  }

  async getFileHandle(name, options = {}) {
    let entry = this._files.get(name);
    if (!entry) {
      if (!options.create) throw notFoundError('File', name);
      entry = { data: new Uint8Array(0) };
      this._files.set(name, entry);
    }
    return new MemoryFileHandle(entry);
  }

  async removeEntry(name) {
    if (this._files.delete(name) || this._dirs.delete(name)) return;
    throw notFoundError('Entry', name);
  }

  async *keys() {
    for (const key of this._files.keys()) yield key;
    for (const key of this._dirs.keys()) yield key;
  }
}

export function createMemoryOpfsStorage() {
  const root = new MemoryDirectoryHandle();
  return {
    async getDirectory() {
      return root;
    },
    async persist() {
      return false;
    },
  };
}

let fallbackStorage;

export function resolveOpfsStorage() {
  const storage = globalThis.navigator?.storage;
  if (storage && typeof storage.getDirectory === 'function') {
    return storage;
  }
  if (!fallbackStorage) {
    fallbackStorage = createMemoryOpfsStorage();
  }
  return fallbackStorage;
}
