import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { SEARCH_BASE_URL } from "./config";
import type { SearchHit, SearchManifest, WorkerRequest, WorkerResponse } from "./types";
import "./styles.css";

const EXAMPLES = ["无语", "别画饼了", "我裂开了", "抱头崩溃", "doro 跳舞", "笑死"];

function App() {
  const worker = useRef<Worker>();
  const requestId = useRef(0);
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [status, setStatus] = useState("正在准备关键词索引");
  const [backend, setBackend] = useState("关键词");
  const [elapsed, setElapsed] = useState(0);
  const [phase, setPhase] = useState<"idle" | "keyword" | "hybrid">("idle");
  const [manifest, setManifest] = useState<SearchManifest>();
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const instance = new Worker(new URL("./worker/search.worker.ts", import.meta.url), { type: "module" });
    worker.current = instance;
    instance.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const message = event.data;
      if (message.type === "status") {
        setStatus(message.status);
        if (message.backend) setBackend(message.backend);
      }
      if (message.type === "ready") {
        setManifest(message.manifest);
        setReady(true);
        setStatus("关键词搜索已就绪，语义索引在后台加载");
      }
      if (message.type === "results" && message.requestId === requestId.current) {
        setHits(message.hits);
        setPhase(message.phase);
        setElapsed(message.elapsedMs);
        setBackend(message.backend);
      }
      if (message.type === "error") setStatus(message.message);
    };
    const baseUrl = new URL(SEARCH_BASE_URL.endsWith("/") ? SEARCH_BASE_URL : `${SEARCH_BASE_URL}/`, location.href).href;
    instance.postMessage({ type: "init", baseUrl } satisfies WorkerRequest);
    return () => instance.terminate();
  }, []);

  function search(next = query) {
    const value = next.trim();
    setQuery(next);
    if (!value || !worker.current || !ready) return;
    requestId.current += 1;
    setPhase("idle");
    worker.current.postMessage({ type: "search", requestId: requestId.current, query: value } satisfies WorkerRequest);
  }

  return (
    <main>
      <header className="hero">
        <nav>
          <a className="brand" href="./" aria-label="表情雷达首页">
            <span className="brand-mark">◉</span>
            表情雷达
          </a>
          <span className="runtime-pill"><i /> 纯浏览器 · 单线程 CPU</span>
        </nav>

        <div className="hero-copy">
          <p className="eyebrow">CHINESE MEME SEARCH / 语义 + 关键词</p>
          <h1>说人话，<br /><span>找对表情。</span></h1>
          <p className="intro">不用记文件名。输入一句“我裂开了”或“别画饼了”，OCR、文件名与视觉理解会一起帮你找。</p>
        </div>

        <form className="search-box" onSubmit={(event) => { event.preventDefault(); search(); }}>
          <label htmlFor="query">搜索表情包</label>
          <div className="search-row">
            <span className="search-icon">⌕</span>
            <input
              id="query"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="例如：无语、我裂开了、拒绝但不想太直接"
              autoComplete="off"
            />
            <button disabled={!ready || !query.trim()} type="submit">开始搜索 <span>↗</span></button>
          </div>
        </form>

        <div className="examples" aria-label="示例查询">
          <span>试试看</span>
          {EXAMPLES.map((example) => <button key={example} onClick={() => search(example)} disabled={!ready}>{example}</button>)}
        </div>
      </header>

      <section className="workspace" aria-live="polite">
        <div className="status-bar">
          <div>
            <span className={`status-dot ${backend === "纯关键词" ? "warn" : ""}`} />
            <strong>{status}</strong>
            <small>{manifest ? `${manifest.image_count} 张图片 · ${manifest.vector_count} 个独立向量` : "正在读取静态索引"}</small>
          </div>
          <div className="metrics">
            <span>后端 <b>{backend}</b></span>
            {phase !== "idle" && <span>耗时 <b>{elapsed.toFixed(0)} ms</b></span>}
          </div>
        </div>

        {phase === "idle" && !hits.length ? (
          <div className="empty-state">
            <div className="radar"><i /><i /><i /><b /></div>
            <h2>{ready ? "雷达已开启" : "正在校准雷达"}</h2>
            <p>{ready ? "输入一句中文，先看关键词结果，语义模型就绪后会自动更新排序。" : "轻量关键词索引会最先可用，页面不会等待大模型下载。"}</p>
          </div>
        ) : (
          <>
            <div className="results-heading">
              <div>
                <p className="eyebrow">SEARCH RESULTS</p>
                <h2>找到 {hits.length} 个合适的表情</h2>
              </div>
              <span className={`phase-badge ${phase}`}>{phase === "hybrid" ? "混合排序已更新" : "关键词预览"}</span>
            </div>
            <div className="grid">
              {hits.map((hit, index) => (
                <article className="card" key={hit.image.id}>
                  <div className="image-wrap">
                    <img src={hit.image.image_url} alt={hit.image.ocr_text_clean || hit.image.filename_text_clean || "表情包"} loading="lazy" />
                    <span className="rank">#{String(index + 1).padStart(2, "0")}</span>
                    <span className="score">{Math.round(hit.score * 100)}%</span>
                  </div>
                  <div className="card-body">
                    <div className="reason-row">
                      {hit.reasons.slice(0, 2).map((reason) => <span key={reason}>{reason}</span>)}
                    </div>
                    <h3>{hit.image.ocr_text_clean || hit.image.filename_text_clean || "无文字表情"}</h3>
                    <p>{hit.image.description || hit.image.vision_text_clean || hit.image.category_text_clean}</p>
                    <footer>
                      <span>{hit.image.collection || "demo"}</span>
                      <span>{hit.image.category_text_clean || "未分类"}</span>
                    </footer>
                  </div>
                </article>
              ))}
            </div>
          </>
        )}
      </section>

      <footer className="page-footer">
        <span>表情雷达 / 本地混合检索</span>
        <span>数据、索引、模型来源均可配置 · 无后端</span>
      </footer>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
