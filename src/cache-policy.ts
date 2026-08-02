export function cacheKeysToInvalidate(currentVersion: string, keys: IDBValidKey[]): IDBValidKey[] {
  const keepPrefix = `data:${currentVersion}:`;
  return keys.filter((key) => {
    const value = String(key);
    return value.startsWith("data:") && !value.startsWith(keepPrefix);
  });
}
