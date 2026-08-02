import { describe, expect, it } from "vitest";
import { decodeHnsw, encodeHnsw } from "../src/binary";
import { exactSearch, normalizeVector } from "../src/exact";
import { buildHnsw, searchHnsw } from "../src/hnsw";

function corpus(count: number, dimension: number): Float32Array {
  const output = new Float32Array(count * dimension);
  let state = 42;
  for (let row = 0; row < count; row += 1) {
    const values = new Float32Array(dimension);
    for (let d = 0; d < dimension; d += 1) {
      state = (state * 1664525 + 1013904223) >>> 0;
      values[d] = state / 0xffffffff - 0.5;
    }
    output.set(normalizeVector(values), row * dimension);
  }
  return output;
}

describe("HNSW", () => {
  it("Node/浏览器共享格式可往返", () => {
    const vectors = corpus(80, 16);
    const graph = buildHnsw(vectors, 16, { m: 12, efConstruction: 48, seed: 7 });
    const decoded = decodeHnsw(encodeHnsw(graph).buffer);
    expect(decoded.levels).toEqual(graph.levels);
    expect(decoded.layers).toEqual(graph.layers);
  });

  it("相对精确扫描的 Top-1 召回率达到 90%", () => {
    const vectors = corpus(160, 16);
    const graph = buildHnsw(vectors, 16, { m: 16, efConstruction: 80, seed: 11 });
    let recalled = 0;
    for (let row = 0; row < 30; row += 1) {
      const query = vectors.slice(row * 16, (row + 1) * 16);
      const exact = exactSearch(query, vectors, 16, 1)[0].vectorIndex;
      const approximate = searchHnsw(query, graph, vectors, 1, 80)[0].vectorIndex;
      if (exact === approximate) recalled += 1;
    }
    expect(recalled / 30).toBeGreaterThanOrEqual(0.9);
  });
});
