import { dotAt, type VectorHit } from "./exact";

export interface HnswGraph {
  dimension: number;
  m: number;
  efConstruction: number;
  entryPoint: number;
  maxLevel: number;
  levels: Uint8Array;
  layers: number[][][];
}

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function randomLevel(random: () => number, m: number): number {
  return Math.min(15, Math.floor(-Math.log(Math.max(random(), 1e-9)) / Math.log(m)));
}

function searchLayer(
  query: Float32Array,
  graph: HnswGraph,
  vectors: Float32Array,
  entries: number[],
  ef: number,
  layer: number,
  nodeLimit = graph.levels.length,
): VectorHit[] {
  const visited = new Set<number>();
  const candidates: VectorHit[] = [];
  const best: VectorHit[] = [];
  for (const node of entries) {
    if (node >= nodeLimit || graph.levels[node] < layer) continue;
    const hit = { vectorIndex: node, score: dotAt(query, vectors, graph.dimension, node) };
    candidates.push(hit); best.push(hit); visited.add(node);
  }
  while (candidates.length) {
    candidates.sort((a, b) => b.score - a.score);
    const current = candidates.shift()!;
    best.sort((a, b) => a.score - b.score);
    if (best.length >= ef && current.score < best[0].score) break;
    for (const neighbor of graph.layers[layer]?.[current.vectorIndex] ?? []) {
      if (neighbor >= nodeLimit || visited.has(neighbor)) continue;
      visited.add(neighbor);
      const hit = { vectorIndex: neighbor, score: dotAt(query, vectors, graph.dimension, neighbor) };
      if (best.length < ef || hit.score > best[0].score) {
        candidates.push(hit);
        best.push(hit);
        best.sort((a, b) => a.score - b.score);
        if (best.length > ef) best.shift();
      }
    }
  }
  return best.sort((a, b) => b.score - a.score);
}

function rowVector(vectors: Float32Array, dimension: number, row: number): Float32Array {
  return vectors.slice(row * dimension, (row + 1) * dimension);
}

function trimNeighbors(graph: HnswGraph, vectors: Float32Array, node: number, layer: number): void {
  const list = graph.layers[layer][node];
  if (list.length <= graph.m) return;
  const query = rowVector(vectors, graph.dimension, node);
  list.sort((a, b) => dotAt(query, vectors, graph.dimension, b) - dotAt(query, vectors, graph.dimension, a));
  list.length = graph.m;
}

export function buildHnsw(
  vectors: Float32Array,
  dimension: number,
  options: { m: number; efConstruction: number; seed: number },
): HnswGraph {
  if (vectors.length % dimension) throw new Error("HNSW 输入向量长度错误");
  const count = vectors.length / dimension;
  const random = seeded(options.seed);
  const levels = Uint8Array.from({ length: count }, () => randomLevel(random, options.m));
  const maxLevel = levels.length ? Math.max(...levels) : 0;
  const layers = Array.from({ length: maxLevel + 1 }, () =>
    Array.from({ length: count }, () => [] as number[]),
  );
  const graph: HnswGraph = {
    dimension, m: options.m, efConstruction: options.efConstruction,
    entryPoint: count ? 0 : 0xffffffff, maxLevel: count ? levels[0] : 0, levels, layers,
  };
  if (!count) return graph;
  for (let node = 1; node < count; node += 1) {
    const query = rowVector(vectors, dimension, node);
    let entry = graph.entryPoint;
    for (let layer = graph.maxLevel; layer > levels[node]; layer -= 1) {
      const best = searchLayer(query, graph, vectors, [entry], 1, layer, node);
      if (best[0]) entry = best[0].vectorIndex;
    }
    for (let layer = Math.min(levels[node], graph.maxLevel); layer >= 0; layer -= 1) {
      const candidates = searchLayer(query, graph, vectors, [entry], options.efConstruction, layer, node);
      const selected = candidates.slice(0, options.m).map((hit) => hit.vectorIndex);
      graph.layers[layer][node].push(...selected);
      for (const neighbor of selected) {
        graph.layers[layer][neighbor].push(node);
        trimNeighbors(graph, vectors, neighbor, layer);
      }
      if (selected.length) entry = selected[0];
    }
    if (levels[node] > graph.maxLevel) {
      graph.entryPoint = node;
      graph.maxLevel = levels[node];
    }
  }
  return graph;
}

export function searchHnsw(
  query: Float32Array,
  graph: HnswGraph,
  vectors: Float32Array,
  topK: number,
  efSearch: number,
): VectorHit[] {
  if (graph.entryPoint === 0xffffffff || !graph.levels.length) return [];
  let entry = graph.entryPoint;
  for (let layer = graph.maxLevel; layer > 0; layer -= 1) {
    const best = searchLayer(query, graph, vectors, [entry], 1, layer);
    if (best[0]) entry = best[0].vectorIndex;
  }
  return searchLayer(query, graph, vectors, [entry], Math.max(topK, efSearch), 0).slice(0, topK);
}
