import { describe, expect, it } from "vitest";
import { normalizeVector } from "../src/exact";
import { semanticSearchWithFallback } from "../src/search-backend";
import type { HnswGraph } from "../src/hnsw";

describe("降级流程", () => {
  it("没有 HNSW 时使用精确扫描", () => {
    const result = semanticSearchWithFallback(
      normalizeVector(new Float32Array([1, 0])),
      new Float32Array([1, 0, 0, 1]),
      2,
    );
    expect(result.backend).toBe("TypedArray 精确扫描");
    expect(result.hits[0].vectorIndex).toBe(0);
  });

  it("损坏 HNSW 查询自动降级", () => {
    const broken = {
      dimension: 3, m: 1, efConstruction: 1, entryPoint: 99, maxLevel: 0,
      levels: new Uint8Array([0]), layers: [[[]]],
    } satisfies HnswGraph;
    const result = semanticSearchWithFallback(
      new Float32Array([1, 0]),
      new Float32Array([1, 0, 0, 1]),
      2,
      broken,
    );
    expect(result.backend).toBe("TypedArray 精确扫描");
    expect(result.fallbackReason).toBeTruthy();
  });
});
