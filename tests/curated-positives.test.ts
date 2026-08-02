import { describe, expect, it } from "vitest";
import { validateAndExpand } from "../scripts/build-curated-positives";

const dataset = {
  schema_version: 1,
  version: "test-v1",
  purpose: "test",
  policy: [],
  groups: [
    {
      id: "quit-01",
      domain: "work" as const,
      scenario: "离职",
      intent: "辞职",
      bucket: "negative" as const,
      priority: "high" as const,
      queries: ["准备辞职", "这班不干了"],
      positive: { image_id: "image-1", field: "ocr" as const, text: "我要辞职" },
      rationale: "test",
    },
  ],
};

const images = [{ id: "image-1", collection: "fixture", ocr_text_clean: "我要辞职" }];

describe("curated positive supervision", () => {
  it("expands reviewed groups into compatible training rows", () => {
    const result = validateAndExpand(dataset, images, []);
    expect(result.errors).toEqual([]);
    expect(result.output.queries).toHaveLength(2);
    expect(result.output.queries[0]).toMatchObject({
      known_positive_image_id: "image-1",
      known_positive_text: "我要辞职",
      known_positive_field: "ocr",
      positive_confidence: "reviewed",
    });
  });

  it("rejects exact overlap with frozen holdouts", () => {
    const result = validateAndExpand(dataset, images, ["准备辞职"]);
    expect(result.report.exact_holdout_overlap_count).toBe(1);
    expect(result.errors.join("\n")).toContain("准备辞职");
  });
});

