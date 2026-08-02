import { describe, expect, it } from "vitest";
import { exactSearch, normalizeVector } from "../src/exact";
import { buildKeywordIndex, searchKeywords, tokenize } from "../src/keyword";
import { aggregateSemantic } from "../src/ranking";
import { derivePublicEmoji } from "../src/normalize";

describe("关键词与精确扫描", () => {
  const images = [
    derivePublicEmoji({ original_filename: "别画饼了.gif", ocr_text: "别给我画饼", collection: "奶龙" }, "a"),
    derivePublicEmoji({ original_filename: "开心跳舞.gif", description: "doro 开心跳舞", collection: "doro" }, "b"),
  ];
  images.forEach((image) => { image.content_fingerprint = "x"; });

  it("生成单字、二元组、完整短句和英文词", () => {
    expect(tokenize("抱头崩溃 doro")).toEqual(expect.arrayContaining(["抱", "抱头", "抱头崩溃", "doro"]));
  });

  it("关键词召回正确图片", () => {
    expect(searchKeywords("别画饼", buildKeywordIndex(images))[0].imageIndex).toBe(0);
    expect(searchKeywords("doro 跳舞", buildKeywordIndex(images))[0].imageIndex).toBe(1);
  });

  it("精确扫描返回最大余弦", () => {
    const vectors = new Float32Array([1, 0, 0, 1, -1, 0]);
    expect(exactSearch(normalizeVector(new Float32Array([0.9, 0.1])), vectors, 2, 1)[0].vectorIndex).toBe(0);
  });

  it("多向量按字段权重取 max", () => {
    const result = aggregateSemantic(
      [{ vectorIndex: 0, score: 0.8 }, { vectorIndex: 1, score: 0.9 }],
      [{ imageIndex: 0, field: "ocr" }, { imageIndex: 0, field: "vision" }],
    );
    expect(result.get(0)?.score).toBeCloseTo(0.8);
    expect(result.get(0)?.field).toBe("ocr");
  });
});
