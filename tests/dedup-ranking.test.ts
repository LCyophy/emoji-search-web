import { describe, expect, it } from "vitest";
import { derivePublicEmoji } from "../src/normalize";
import { rankImages } from "../src/ranking";

describe("结果文案去重", () => {
  it("相同长 OCR 文案只保留最高分图片", () => {
    const images = [
      derivePublicEmoji({ ocr_text: "又要出门卖命了", collection: "opossum" }, "x"),
      derivePublicEmoji({ ocr_text: "又要出门卖命了", collection: "opossum" }, "y"),
    ];
    const semantic = new Map([
      [0, { score: 0.9, field: "ocr" }],
      [1, { score: 0.8, field: "ocr" }],
    ]);
    expect(rankImages("卖命", images, [], semantic, "hybrid")).toHaveLength(1);
  });

  it("短回复不误去重", () => {
    const images = [
      derivePublicEmoji({ ocr_text: "收到", collection: "a" }, "x"),
      derivePublicEmoji({ ocr_text: "收到", collection: "b" }, "y"),
    ];
    const semantic = new Map([
      [0, { score: 0.9, field: "ocr" }],
      [1, { score: 0.8, field: "ocr" }],
    ]);
    expect(rankImages("收到", images, [], semantic, "hybrid")).toHaveLength(2);
  });
});
