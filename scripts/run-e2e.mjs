import { spawn } from "node:child_process";

const port = Number(process.env.E2E_PORT || 4174);
const baseURL = `http://127.0.0.1:${port}`;
const server = spawn(process.execPath, ["scripts/static-preview.mjs", String(port)], {
  cwd: process.cwd(),
  stdio: "inherit",
});

async function waitUntilReady() {
  for (let attempt = 0; attempt < 60; attempt += 1) {
    try {
      const response = await fetch(baseURL);
      if (response.ok) return;
    } catch {}
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  throw new Error("E2E 静态服务器启动超时");
}

let exitCode = 1;
try {
  await waitUntilReady();
  const runner = spawn(process.execPath, ["node_modules/@playwright/test/cli.js", "test", ...process.argv.slice(2)], {
    cwd: process.cwd(),
    stdio: "inherit",
    env: { ...process.env, E2E_BASE_URL: baseURL },
  });
  exitCode = await new Promise((resolve) => runner.once("exit", (code) => resolve(code ?? 1)));
} finally {
  server.kill("SIGTERM");
}
process.exitCode = exitCode;
