import { openDB, type IDBPDatabase } from "idb";
import { cacheKeysToInvalidate } from "./cache-policy";

const DB_NAME = "emoji-search-cache";
const DB_VERSION = 1;
const STORE = "artifacts";
let database: Promise<IDBPDatabase> | undefined;

function db(): Promise<IDBPDatabase> {
  database ??= openDB(DB_NAME, DB_VERSION, {
    upgrade(instance) {
      if (!instance.objectStoreNames.contains(STORE)) instance.createObjectStore(STORE);
    },
  });
  return database;
}

export async function sha256Hex(buffer: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return [...new Uint8Array(digest)].map((value) => value.toString(16).padStart(2, "0")).join("");
}

export async function invalidateOtherVersions(dataVersion: string): Promise<void> {
  const instance = await db();
  const keys = await instance.getAllKeys(STORE);
  await Promise.all(cacheKeysToInvalidate(dataVersion, keys).map((key) => instance.delete(STORE, key)));
}

export async function fetchCached(
  url: string,
  dataVersion: string,
  expectedSha?: string,
): Promise<ArrayBuffer> {
  const instance = await db();
  const key = `data:${dataVersion}:${url}`;
  const cached = await instance.get(STORE, key) as ArrayBuffer | undefined;
  if (cached && (!expectedSha || await sha256Hex(cached) === expectedSha)) return cached;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} ${url}`);
  const buffer = await response.arrayBuffer();
  if (expectedSha && await sha256Hex(buffer) !== expectedSha) throw new Error(`${url} SHA-256 校验失败`);
  await instance.put(STORE, buffer, key);
  return buffer;
}

export async function cacheModelResponse(url: string, loader: () => Promise<Response>): Promise<Response> {
  const instance = await db();
  const key = `model:${url}`;
  const cached = await instance.get(STORE, key) as { body: ArrayBuffer; headers: [string, string][] } | undefined;
  if (cached) return new Response(cached.body.slice(0), { headers: cached.headers });
  const response = await loader();
  if (!response.ok) return response;
  const body = await response.arrayBuffer();
  const headers = [...response.headers.entries()];
  await instance.put(STORE, { body, headers }, key);
  return new Response(body.slice(0), { status: response.status, statusText: response.statusText, headers });
}

export async function cacheManifest(url: string, manifest: unknown): Promise<void> {
  const instance = await db();
  await instance.put(STORE, manifest, `manifest:${url}`);
}

export async function clearCacheForTests(): Promise<void> {
  const instance = await db();
  await instance.clear(STORE);
}
