import { SEARCH_CONFIG } from "./config";
import { exactSearch, type VectorHit } from "./exact";
import { searchHnsw, type HnswGraph } from "./hnsw";

export interface BackendResult {
  hits: VectorHit[];
  backend: "HNSW" | "TypedArray 精确扫描";
  fallbackReason?: string;
}

export function semanticSearchWithFallback(
  query: Float32Array,
  vectors: Float32Array,
  dimension: number,
  graph?: HnswGraph,
): BackendResult {
  if (graph) {
    try {
      const count = vectors.length / dimension;
      if (graph.dimension !== dimension || graph.levels.length !== count || graph.entryPoint >= count) {
        throw new Error("HNSW 元数据与向量文件不兼容");
      }
      return {
        hits: searchHnsw(query, graph, vectors, SEARCH_CONFIG.semanticVectorTopK, SEARCH_CONFIG.hnsw.efSearch),
        backend: "HNSW",
      };
    } catch (error) {
      return {
        hits: exactSearch(query, vectors, dimension, SEARCH_CONFIG.semanticVectorTopK),
        backend: "TypedArray 精确扫描",
        fallbackReason: String(error),
      };
    }
  }
  return {
    hits: exactSearch(query, vectors, dimension, SEARCH_CONFIG.semanticVectorTopK),
    backend: "TypedArray 精确扫描",
  };
}
