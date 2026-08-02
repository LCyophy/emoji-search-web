import type { KeywordIndex, PublicEmoji } from "./types";
import { cleanText } from "./normalize";

const HAN = /\p{Script=Han}/u;
const ENGLISH = /[a-z][a-z0-9_-]*/gi;

export function tokenize(text: string): string[] {
  const normalized = cleanText(text).toLowerCase();
  const han = [...normalized].filter((char) => HAN.test(char));
  const tokens = new Set<string>(han);
  for (let i = 0; i + 1 < han.length; i += 1) tokens.add(han[i] + han[i + 1]);
  const compact = han.join("");
  if (compact.length >= 2) tokens.add(compact);
  for (const word of normalized.match(ENGLISH) ?? []) tokens.add(word);
  return [...tokens];
}

export function buildKeywordIndex(images: PublicEmoji[]): KeywordIndex {
  const mutable = new Map<string, number[]>();
  images.forEach((image, index) => {
    for (const term of new Set(tokenize(image.lexical_text))) {
      const postings = mutable.get(term) ?? [];
      postings.push(index);
      mutable.set(term, postings);
    }
  });
  return { terms: new Map([...mutable].map(([term, ids]) => [term, Uint32Array.from(ids)])) };
}

export interface LexicalMatch { imageIndex: number; score: number; matchedTerms: string[] }

export function searchKeywords(query: string, index: KeywordIndex): LexicalMatch[] {
  const terms = tokenize(query);
  if (!terms.length) return [];
  const scores = new Map<number, { weighted: number; matched: string[] }>();
  for (const term of terms) {
    const postings = index.terms.get(term);
    if (!postings) continue;
    const weight = [...term].length >= 2 ? 2 : 1;
    for (const imageIndex of postings) {
      const current = scores.get(imageIndex) ?? { weighted: 0, matched: [] };
      current.weighted += weight;
      current.matched.push(term);
      scores.set(imageIndex, current);
    }
  }
  const max = Math.max(1, terms.reduce((sum, term) => sum + ([...term].length >= 2 ? 2 : 1), 0));
  return [...scores].map(([imageIndex, value]) => ({
    imageIndex,
    score: Math.min(1, value.weighted / max),
    matchedTerms: value.matched,
  })).sort((a, b) => b.score - a.score);
}
