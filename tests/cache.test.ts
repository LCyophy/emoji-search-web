import { describe, expect, it } from "vitest";
import { cacheKeysToInvalidate } from "../src/cache-policy";
import { rankImages } from "../src/ranking";
import { derivePublicEmoji } from "../src/normalize";

describe("缓存失效与模型降级", () => {
  it("只清理旧数据版本，保留当前版本和模型缓存", () => {
    const keys = [
      "data:v1:index.json",
      "data:v2:index.json",
      "data:v2:vectors.bin",
      "model:https://huggingface.co/model.onnx",
      "manifest:/search/manifest.json",
    ];
    expect(cacheKeysToInvalidate("v2", keys)).toEqual(["data:v1:index.json"]);
  });

  it("模型失败时关键词结果仍可独立排序", () => {
    const image = derivePublicEmoji({ original_filename: "无语.gif", ocr_text: "真的无语" }, "demo:1");
    const hits = rankImages("无语", [image], [{ imageIndex: 0, score: 1, matchedTerms: ["无", "语", "无语"] }]);
    expect(hits).toHaveLength(1);
    expect(hits[0].phase).toBe("keyword");
    expect(hits[0].reasons.join(" ")).toContain("关键词");
  });
});
