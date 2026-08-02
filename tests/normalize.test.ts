import { describe, expect, it } from "vitest";
import { cleanCategory, cleanFilename, cleanOcr, derivePublicEmoji } from "../src/normalize";

describe("清洗", () => {
  it("生成独立派生字段且不覆盖原字段", () => {
    const source = {
      original_filename: "奶龙00021-别再给我画饼了-无语.gif",
      ocr_text: "别再给我画饼了\n别再给我画饼了",
      description: "这是一张表情包。奶龙双手抱胸",
      category_path: "001Nailong_奶龙/BQB",
      ocr_boxes: [{ text: "内部字段" }],
    };
    const image = derivePublicEmoji(source, "demo:000000000001");
    expect(source.original_filename).toContain("00021");
    expect(image.filename_text_clean).toContain("别再给我画饼了");
    expect(image.ocr_text_clean).toBe("别再给我画饼了");
    expect(image.vision_text_clean).not.toContain("这是一张表情包");
    expect(image).not.toHaveProperty("ocr_boxes");
  });

  it("过滤无意义文件名并清理分类", () => {
    expect(cleanFilename("IMG_20260731.jpg")).toBe("");
    expect(cleanFilename("a0f449c96b275f422bde110269e81115.gif")).toBe("");
    expect(cleanCategory("015Golden_Curator_Panda金馆长熊猫🐼BQB")).toContain("Golden");
  });

  it("OCR 去重并保留中文标点", () => {
    expect(cleanOcr("真的？\n真的？\n 无语！ ")).toBe("真的？ 无语！");
  });
});
