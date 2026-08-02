import { MODEL_CONFIG } from "./config";
import { normalizeVector } from "./exact";
import { tokenize } from "./keyword";

const SYNONYMS: Record<string, string> = {
  "裂开": "崩溃 破防 难受", "画饼": "承诺 拒绝 不相信", "无语": "沉默 嫌弃 怀疑",
  "笑死": "好笑 大笑 开心", "别": "拒绝 不要", "生气": "愤怒 火大", "跳舞": "舞蹈 蹦迪",
};

function hash(text: string): number {
  let value = 2166136261;
  for (const char of text) value = Math.imul(value ^ char.codePointAt(0)!, 16777619);
  return value >>> 0;
}

export function fixtureEmbed(text: string, dimension: number = MODEL_CONFIG.dimension): Float32Array {
  const expanded = `${text} ${Object.entries(SYNONYMS).filter(([term]) => text.includes(term)).map(([, value]) => value).join(" ")}`;
  const vector = new Float32Array(dimension);
  for (const token of tokenize(expanded)) {
    const value = hash(token);
    vector[value % dimension] += (value & 1) ? 1 : -1;
    vector[(value >>> 8) % dimension] += 0.5;
  }
  return normalizeVector(vector);
}
