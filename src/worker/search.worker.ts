/// <reference lib="webworker" />
import { SEARCH_CONFIG } from "../config";
import { decodeHnsw, decodeKeywordIndex, decodeVectorMap, decodeVectors } from "../binary";
import { exactSearch } from "../exact";
import { fixtureEmbed } from "../fixture-embed";
import { searchHnsw, type HnswGraph } from "../hnsw";
import { searchKeywords } from "../keyword";
import { getTextEmbedder } from "../model";
import { aggregateSemantic, rankImages } from "../ranking";
import { cacheManifest, fetchCached, invalidateOtherVersions } from "../storage";
import type { KeywordIndex, PublicEmoji, SearchManifest, VectorMapEntry, WorkerRequest, WorkerResponse } from "../types";

const scope = self as unknown as DedicatedWorkerGlobalScope;
let manifest: SearchManifest | undefined;
let images: PublicEmoji[] = [];
let keywordIndex: KeywordIndex = { terms: new Map() };
let vectors = new Float32Array();
let dimension = 0;
let vectorMap: VectorMapEntry[] = [];
let hnsw: HnswGraph | undefined;
let semanticReady: Promise<void> | undefined;
let embedderReady: Promise<(text: string) => Promise<Float32Array>> | undefined;
let backend = "keyword";
let baseUrl = "";

function send(message: WorkerResponse): void { scope.postMessage(message); }
function url(name: string): string { return `${baseUrl.replace(/\/$/, "")}/${name}`; }

async function loadFile(name: string): Promise<ArrayBuffer> {
  if (!manifest) throw new Error("manifest 未加载");
  return fetchCached(url(name), manifest.data_version, manifest.files[name]?.sha256);
}

async function init(requestBaseUrl: string): Promise<void> {
  baseUrl = requestBaseUrl;
  send({ type: "status", status: "正在加载关键词索引" });
  const manifestResponse = await fetch(url("manifest.json"), { cache: "no-cache" });
  if (!manifestResponse.ok) throw new Error(`manifest 加载失败：${manifestResponse.status}`);
  manifest = await manifestResponse.json() as SearchManifest;
  await cacheManifest(url("manifest.json"), manifest);
  await invalidateOtherVersions(manifest.data_version);
  const [imageBuffer, keywordBuffer] = await Promise.all([loadFile("index.json"), loadFile("keyword-index.bin")]);
  images = JSON.parse(new TextDecoder().decode(imageBuffer)) as PublicEmoji[];
  keywordIndex = decodeKeywordIndex(keywordBuffer);
  send({ type: "ready", manifest });
  semanticReady = loadSemanticArtifacts();
}

async function loadSemanticArtifacts(): Promise<void> {
  if (!manifest) return;
  try {
    send({ type: "status", status: "正在后台加载语义索引" });
    const [vectorBuffer, mapBuffer] = await Promise.all([loadFile("vectors.bin"), loadFile("vector-map.bin")]);
    ({ dimension, vectors } = decodeVectors(vectorBuffer));
    vectorMap = decodeVectorMap(mapBuffer);
    const preferExactScan = vectorMap.length <= SEARCH_CONFIG.exactScanMaxVectors;
    try {
      hnsw = preferExactScan ? undefined : decodeHnsw(await loadFile("hnsw.bin"));
      backend = preferExactScan ? "TypedArray exact scan" : "HNSW";
    } catch (error) {
      hnsw = undefined;
      backend = "TypedArray 精确扫描";
      send({ type: "status", status: "HNSW 不可用，已自动切换精确扫描", detail: String(error), backend });
    }
    embedderReady = manifest.embedder === "fixture"
      ? Promise.resolve(async (text: string) => fixtureEmbed(text, dimension))
      : getTextEmbedder();
    await embedderReady;
    send({ type: "status", status: "混合搜索已就绪", backend });
  } catch (error) {
    embedderReady = undefined;
    backend = "纯关键词";
    send({ type: "status", status: "语义模型不可用，已自动切换纯关键词", detail: String(error), backend });
  }
}

async function search(requestId: number, query: string): Promise<void> {
  const started = performance.now();
  const lexical = searchKeywords(query, keywordIndex);
  send({
    type: "results", requestId, phase: "keyword",
    hits: rankImages(query, images, lexical), elapsedMs: performance.now() - started, backend: "关键词",
  });
  await semanticReady;
  if (!embedderReady || !vectors.length) return;
  try {
    const queryVector = await embedderReady.then((embed) => embed(query));
    let vectorHits;
    if (hnsw) {
      try {
        vectorHits = searchHnsw(queryVector, hnsw, vectors, SEARCH_CONFIG.semanticVectorTopK, SEARCH_CONFIG.hnsw.efSearch);
      } catch (error) {
        hnsw = undefined;
        backend = "TypedArray 精确扫描";
        send({ type: "status", status: "HNSW 查询失败，已自动切换精确扫描", detail: String(error), backend });
        vectorHits = exactSearch(queryVector, vectors, dimension, SEARCH_CONFIG.semanticVectorTopK);
      }
    } else vectorHits = exactSearch(queryVector, vectors, dimension, SEARCH_CONFIG.semanticVectorTopK);
    const semantic = aggregateSemantic(vectorHits, vectorMap);
    send({
      type: "results", requestId, phase: "hybrid",
      hits: rankImages(query, images, lexical, semantic, "hybrid"),
      elapsedMs: performance.now() - started, backend,
    });
  } catch (error) {
    backend = "纯关键词";
    send({ type: "status", status: "模型推理失败，本次保留关键词结果", detail: String(error), backend });
  }
}

scope.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const message = event.data;
  if (message.type === "init") init(message.baseUrl).catch((error) =>
    send({ type: "error", message: String(error), recoverable: true }));
  if (message.type === "search") void search(message.requestId, message.query);
  if (message.type === "retry-model") semanticReady = loadSemanticArtifacts();
};
