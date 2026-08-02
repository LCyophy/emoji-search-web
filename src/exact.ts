export interface VectorHit { vectorIndex: number; score: number }

export function dotAt(query: Float32Array, vectors: Float32Array, dimension: number, row: number): number {
  let score = 0;
  const offset = row * dimension;
  for (let i = 0; i < dimension; i += 1) score += query[i] * vectors[offset + i];
  return score;
}

export function exactSearch(query: Float32Array, vectors: Float32Array, dimension: number, topK: number): VectorHit[] {
  if (vectors.length % dimension) throw new Error("向量文件长度与维度不匹配");
  const hits: VectorHit[] = [];
  for (let row = 0; row < vectors.length / dimension; row += 1) {
    const hit = { vectorIndex: row, score: dotAt(query, vectors, dimension, row) };
    if (hits.length < topK) {
      hits.push(hit);
      hits.sort((a, b) => a.score - b.score);
    } else if (hit.score > hits[0].score) {
      hits[0] = hit;
      hits.sort((a, b) => a.score - b.score);
    }
  }
  return hits.sort((a, b) => b.score - a.score);
}

export function normalizeVector(vector: Float32Array): Float32Array {
  let norm = 0;
  for (const value of vector) norm += value * value;
  norm = Math.sqrt(norm) || 1;
  return Float32Array.from(vector, (value) => value / norm);
}
