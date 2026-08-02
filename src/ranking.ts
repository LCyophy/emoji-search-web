import { SEARCH_CONFIG } from "./config";
import type { PublicEmoji, SearchHit, VectorMapEntry } from "./types";
import type { LexicalMatch } from "./keyword";
import type { VectorHit } from "./exact";

export function aggregateSemantic(vectorHits: VectorHit[], vectorMap: VectorMapEntry[]): Map<number, { score: number; field: string }> {
  const result = new Map<number, { score: number; field: string }>();
  for (const hit of vectorHits) {
    const mapping = vectorMap[hit.vectorIndex];
    if (!mapping) continue;
    const weighted = Math.max(0, hit.score) * SEARCH_CONFIG.vectorWeights[mapping.field];
    const current = result.get(mapping.imageIndex);
    if (!current || weighted > current.score) result.set(mapping.imageIndex, { score: weighted, field: mapping.field });
  }
  return result;
}

export function rankImages(
  query: string,
  images: PublicEmoji[],
  lexical: LexicalMatch[],
  semantic = new Map<number, { score: number; field: string }>(),
  phase: "keyword" | "hybrid" = "keyword",
): SearchHit[] {
  const lexicalMap = new Map(lexical.map((item) => [item.imageIndex, item]));
  const candidates = new Set([...lexicalMap.keys(), ...semantic.keys()]);
  const cleanQuery = query.trim().toLowerCase();
  const ranked = [...candidates].map((imageIndex) => {
    const image = images[imageIndex];
    const lex = lexicalMap.get(imageIndex);
    const sem = semantic.get(imageIndex);
    const exact = cleanQuery.length >= SEARCH_CONFIG.exactPhraseMinLength &&
      [image.ocr_text_clean, image.filename_text_clean].some((text) => text.toLowerCase().includes(cleanQuery)) ? 1 : 0;
    const sourceText = `${image.collection} ${image.category_text_clean}`.toLowerCase();
    const source = cleanQuery.split(/\s+/).some((term) => term.length > 1 && sourceText.includes(term)) ? 1 : 0;
    const score =
      SEARCH_CONFIG.finalWeights.semantic * (sem?.score ?? 0) +
      SEARCH_CONFIG.finalWeights.lexical * (lex?.score ?? 0) +
      SEARCH_CONFIG.finalWeights.exactPhrase * exact +
      SEARCH_CONFIG.finalWeights.sourceCategory * source;
    const reasons: string[] = [];
    if (exact) reasons.push("完整短句命中");
    if (sem) reasons.push(`${sem.field === "ocr" ? "OCR" : sem.field === "filename" ? "文件名" : "视觉描述"}语义相近`);
    if (lex?.matchedTerms.length) reasons.push(`关键词：${lex.matchedTerms.slice(0, 4).join("、")}`);
    if (source) reasons.push("来源/分类命中");
    return {
      image, score, semanticScore: sem?.score ?? 0, lexicalScore: lex?.score ?? 0,
      exactPhraseBonus: exact, sourceCategoryBonus: source, reasons, phase,
    };
  }).sort((a, b) => b.score - a.score);
  const seenText = new Set<string>();
  return ranked.filter((hit) => {
    const raw = hit.image.ocr_text_clean || hit.image.filename_text_clean;
    const key = raw.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "");
    if (key.length < 6) return true;
    if (seenText.has(key)) return false;
    seenText.add(key);
    return true;
  }).slice(0, SEARCH_CONFIG.topImages);
}
