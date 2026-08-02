import { FORMAT_VERSION } from "./config";
import type { HnswGraph } from "./hnsw";
import type { KeywordIndex, VectorField, VectorMapEntry } from "./types";

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const FIELD_TO_ID: Record<VectorField, number> = { ocr: 1, filename: 2, vision: 3 };
const ID_TO_FIELD = ["", "ocr", "filename", "vision"] as const;

function header(magic: string, payloadBytes: number, extraBytes = 0): Uint8Array {
  const bytes = new Uint8Array(12 + extraBytes);
  const view = new DataView(bytes.buffer);
  bytes.set(encoder.encode(magic), 0);
  view.setUint16(4, FORMAT_VERSION, true);
  view.setUint16(6, 0, true);
  view.setUint32(8, payloadBytes, true);
  return bytes;
}

function checked(bytes: ArrayBuffer, magic: string): { raw: Uint8Array; view: DataView; payload: number } {
  const raw = new Uint8Array(bytes);
  const view = new DataView(bytes);
  if (decoder.decode(raw.slice(0, 4)) !== magic) throw new Error(`${magic} magic 不匹配`);
  if (view.getUint16(4, true) !== FORMAT_VERSION) throw new Error(`${magic} 版本不兼容`);
  const payload = view.getUint32(8, true);
  if (payload + 12 !== raw.byteLength) throw new Error(`${magic} 文件长度错误`);
  return { raw, view, payload };
}

export function encodeKeywordIndex(index: KeywordIndex): Uint8Array {
  const terms = [...index.terms].sort(([a], [b]) => a.localeCompare(b, "zh-CN"));
  const termBytes = terms.map(([term]) => encoder.encode(term));
  const payload = 4 + terms.reduce((sum, [, ids], i) => sum + 2 + termBytes[i].length + 4 + ids.length * 4, 0);
  const output = new Uint8Array(12 + payload);
  output.set(header("EKW1", payload));
  const view = new DataView(output.buffer);
  let offset = 12;
  view.setUint32(offset, terms.length, true); offset += 4;
  terms.forEach(([, ids], i) => {
    view.setUint16(offset, termBytes[i].length, true); offset += 2;
    output.set(termBytes[i], offset); offset += termBytes[i].length;
    view.setUint32(offset, ids.length, true); offset += 4;
    for (const id of ids) { view.setUint32(offset, id, true); offset += 4; }
  });
  return output;
}

export function decodeKeywordIndex(buffer: ArrayBuffer): KeywordIndex {
  const { raw, view } = checked(buffer, "EKW1");
  let offset = 12;
  const count = view.getUint32(offset, true); offset += 4;
  const terms = new Map<string, Uint32Array>();
  for (let i = 0; i < count; i += 1) {
    const length = view.getUint16(offset, true); offset += 2;
    const term = decoder.decode(raw.slice(offset, offset + length)); offset += length;
    const postings = view.getUint32(offset, true); offset += 4;
    const ids = new Uint32Array(postings);
    for (let j = 0; j < postings; j += 1) { ids[j] = view.getUint32(offset, true); offset += 4; }
    terms.set(term, ids);
  }
  return { terms };
}

export function encodeVectors(vectors: Float32Array, dimension: number): Uint8Array {
  const payload = 8 + vectors.byteLength;
  const output = new Uint8Array(12 + payload);
  output.set(header("EVEC", payload));
  const view = new DataView(output.buffer);
  view.setUint32(12, dimension, true);
  view.setUint32(16, vectors.length / dimension, true);
  new Float32Array(output.buffer, 20).set(vectors);
  return output;
}

export function decodeVectors(buffer: ArrayBuffer): { dimension: number; vectors: Float32Array } {
  const { view } = checked(buffer, "EVEC");
  const dimension = view.getUint32(12, true);
  const count = view.getUint32(16, true);
  const vectors = new Float32Array(buffer.slice(20));
  if (vectors.length !== dimension * count) throw new Error("EVEC 计数不匹配");
  return { dimension, vectors };
}

export function encodeVectorMap(entries: VectorMapEntry[]): Uint8Array {
  const payload = 4 + entries.length * 8;
  const output = new Uint8Array(12 + payload);
  output.set(header("EMAP", payload));
  const view = new DataView(output.buffer);
  view.setUint32(12, entries.length, true);
  entries.forEach((entry, i) => {
    const offset = 16 + i * 8;
    view.setUint32(offset, entry.imageIndex, true);
    view.setUint8(offset + 4, FIELD_TO_ID[entry.field]);
  });
  return output;
}

export function decodeVectorMap(buffer: ArrayBuffer): VectorMapEntry[] {
  const { view } = checked(buffer, "EMAP");
  const count = view.getUint32(12, true);
  return Array.from({ length: count }, (_, i) => {
    const offset = 16 + i * 8;
    const field = ID_TO_FIELD[view.getUint8(offset + 4)];
    if (!field) throw new Error("EMAP 字段类型无效");
    return { imageIndex: view.getUint32(offset, true), field };
  });
}

export function encodeHnsw(graph: HnswGraph): Uint8Array {
  const nodeCount = graph.levels.length;
  const adjacencyBytes = graph.layers.reduce((sum, layer) =>
    sum + layer.reduce((inner, list) => inner + 2 + list.length * 4, 0), 0);
  const payload = 24 + nodeCount + adjacencyBytes;
  const output = new Uint8Array(12 + payload);
  output.set(header("EHNS", payload));
  const view = new DataView(output.buffer);
  let offset = 12;
  for (const value of [graph.dimension, nodeCount, graph.m, graph.efConstruction, graph.entryPoint, graph.maxLevel]) {
    view.setUint32(offset, value, true); offset += 4;
  }
  output.set(graph.levels, offset); offset += nodeCount;
  for (const layer of graph.layers) {
    for (const list of layer) {
      view.setUint16(offset, list.length, true); offset += 2;
      for (const neighbor of list) { view.setUint32(offset, neighbor, true); offset += 4; }
    }
  }
  return output;
}

export function decodeHnsw(buffer: ArrayBuffer): HnswGraph {
  const { raw, view } = checked(buffer, "EHNS");
  let offset = 12;
  const dimension = view.getUint32(offset, true); offset += 4;
  const nodeCount = view.getUint32(offset, true); offset += 4;
  const m = view.getUint32(offset, true); offset += 4;
  const efConstruction = view.getUint32(offset, true); offset += 4;
  const entryPoint = view.getUint32(offset, true); offset += 4;
  const maxLevel = view.getUint32(offset, true); offset += 4;
  const levels = Uint8Array.from(raw.slice(offset, offset + nodeCount)); offset += nodeCount;
  const layers = Array.from({ length: maxLevel + 1 }, () => Array.from({ length: nodeCount }, () => [] as number[]));
  for (const layer of layers) for (let node = 0; node < nodeCount; node += 1) {
    const count = view.getUint16(offset, true); offset += 2;
    for (let i = 0; i < count; i += 1) { layer[node].push(view.getUint32(offset, true)); offset += 4; }
  }
  return { dimension, m, efConstruction, entryPoint, maxLevel, levels, layers };
}
