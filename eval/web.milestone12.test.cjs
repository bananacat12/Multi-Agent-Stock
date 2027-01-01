const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");

const html = readFileSync(join(__dirname, "../index.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const filingUrl = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000010/aapl-20260328.htm";

function makeElement(tag) {
  return {
    tag,
    value: "",
    children: [],
    listeners: {},
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
    addEventListener(event, handler) { this.listeners[event] = handler; },
    click() {
      this.clicked = true;
      if (this.listeners.click) this.listeners.click();
    }
  };
}

function boot(extraGlobals = {}) {
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, makeElement(id));
    return elements.get(id);
  };
  const createdElements = [];
  const downloads = [];
  let revoked = [];
  const context = vm.createContext({
    crypto: require("node:crypto").webcrypto,
    AbortController,
    setTimeout,
    clearTimeout,
    Blob: class FakeBlob {
      constructor(parts, opts) {
        this.text = parts.join("");
        this.type = opts?.type;
      }
    },
    URL: {
      createObjectURL(blob) {
        downloads.push(blob);
        return "blob:verified-export";
      },
      revokeObjectURL(url) {
        revoked.push(url);
      }
    },
    document: {
      getElementById: get,
      createElement(tag) {
        const el = makeElement(tag);
        createdElements.push(el);
        return el;
      }
    },
    fetch: () => {
      throw new Error("Export must never call fetch()");
    },
    ...extraGlobals
  });
  vm.runInContext(script, context);
  return {context, get, createdElements, downloads, revoked};
}

test("Market Analysis Markdown export includes verified evidence, strips raw_output, and sanitizes news links", () => {
  const {context, get, createdElements, downloads, revoked} = boot();
  const task = {
    id: "task-m12-1",
    status: "completed",
    artifacts: [{
      data: {
        task_id: "task-m12-1",
        trace_id: "trace-m12-1",
        status: "completed",
        resolved_ticker: "AAPL",
        raw_output: "TOP_SECRET_RAW_LLM_OUTPUT",
        reply: "Verdict: HOLD\nEvidence:\n- price_agent: AAPL ok\n- news_agent: 2 articles",
        synthesis: {mode: "llm", final_verdict: "HOLD"},
        agent_results: [
          {
            agent_name: "price_agent",
            status: "success",
            data: {
              telemetry: {provider_used: "alphavantage", cache_hit: true, fallback_reason: null, data_age: 12.5},
              tool_result: {
                status: "success",
                data: {
                  symbol: "AAPL",
                  snapshot: {symbol: "AAPL", price: 210.5, currency: "USD", change_percent: 1.25, timestamp: "2026-05-26"},
                  technicals: {ema20: 205.2, ema50: 199.8, rsi14: 58.4, trend_hint: "Uptrend (EMA20 > EMA50)"},
                  series: [
                    {date: "2026-05-20", close: 202.0, ema20: 200.5, ema50: 198.0},
                    {date: "2026-05-26", close: 210.5, ema20: 205.2, ema50: 199.8}
                  ]
                }
              }
            }
          },
          {
            agent_name: "news_agent",
            status: "success",
            data: {
              telemetry: {provider_used: "newsapi", cache_hit: false, fallback_reason: null, data_age: 0.0},
              tool_result: {
                status: "success",
                data: {
                  keyword: "AAPL",
                  count: 2,
                  articles: [
                    {
                      title: "Apple [Q2]\nbeats (expectations)",
                      source: "Reuters",
                      url: "https://example.com/apple-q2",
                      publishedAt: "2026-05-26T10:00:00Z"
                    },
                    {
                      title: "Malicious link item",
                      source: "BadSource",
                      url: "javascript:alert(1)",
                      publishedAt: "2026-05-26T09:00:00Z"
                    }
                  ]
                }
              }
            }
          },
          {
            agent_name: "reddit_sentiment_agent",
            status: "success",
            data: {
              telemetry: {provider_used: "yahoo_news_fallback", cache_hit: false, fallback_reason: "reddit_circuit_open", data_age: null},
              tool_result: {
                status: "success",
                data: {
                  query: "AAPL",
                  mean_score: 0.25,
                  pos: 3,
                  neu: 2,
                  neg: 1,
                  source: "yahoo_news_fallback",
                  note: "Reddit unavailable; scored from Yahoo Finance headlines."
                }
              }
            }
          }
        ]
      }
    }]
  };

  context.renderResult(task);
  assert.match(get("output").innerHTML, /id="exportMarkdownButton"/);

  const exportBtn = get("exportMarkdownButton");
  exportBtn.click();

  assert.equal(downloads.length, 1);
  assert.deepEqual(revoked, ["blob:verified-export"]);
  const anchor = createdElements.find(el => el.tag === "a");
  assert.ok(anchor);
  assert.match(anchor.download, /^stock-analysis-AAPL-\d{4}-\d{2}-\d{2}\.md$/);

  const md = downloads[0].text;
  assert.doesNotMatch(md, /TOP_SECRET_RAW_LLM_OUTPUT/);
  assert.match(md, /# Stock Analysis Report — AAPL/);
  assert.match(md, /\*\*Verdict:\*\* HOLD/);
  assert.match(md, /\[Apple \\\[Q2\\\] beats \\\(expectations\\\)\]\(https:\/\/example\.com\/apple-q2\)/);
  assert.doesNotMatch(md, /javascript:alert/);
  assert.match(md, /Malicious link item — BadSource/);
  assert.match(md, /provider=alphavantage, cache_hit=true, data_age=12\.5s/);
  assert.match(md, /- \*\*reddit_sentiment_agent:\*\* provider=yahoo_news_fallback, cache_hit=false, fallback_reason=reddit_circuit_open\n/);
});

test("SEC Filings Markdown export preserves verbatim quotes, enforces safeSecUrl, and keeps renderFilings(data) signature", () => {
  const {context, get, createdElements, downloads, revoked} = boot();
  const data = {
    task_id: "task-sec-1",
    trace_id: "trace-sec-1",
    status: "completed",
    raw_output: "LEAKED_RAW_SEC",
    synthesis: {mode: "filings_qa"},
    reply: "Apple paid $8.8 billion for remaining deemed repatriation tax.",
    data: {
      filings: {
        schema_version: "filings-v1",
        status: "answered",
        snapshot_id: "snap-r13",
        filters_applied: {ticker: "AAPL", period: "FY2026-Q2", as_of: "2026-05-01", as_of_operator: "<="},
        citations: [
          {
            ref_id: "SEC-1",
            ticker: "AAPL",
            form: "10-Q",
            fiscal_period: "FY2026-Q2",
            period_end: "2026-03-28",
            filing_date: "2026-05-01",
            section: "MD&A",
            quote: "Line 1 <script>literal()</script>\nLine 2 $8.8 billion",
            citation_url: filingUrl
          },
          {
            ref_id: "SEC-2",
            ticker: "AAPL",
            form: "10-Q",
            fiscal_period: "FY2026-Q2",
            period_end: "2026-03-28",
            filing_date: "2026-05-01",
            section: "MD&A",
            quote: "Second verbatim quote",
            citation_url: "https://evil.sec.gov.example/Archives/edgar/data/1/000000000000000001/a.htm"
          }
        ]
      }
    }
  };

  // Must work when called directly as renderFilings(data) (Phase 3D compatibility).
  context.renderFilings(data);
  const result = get("output").children[0];
  assert.equal(result.children[0].textContent, "SEC Filings Answer");
  const exportBtn = createdElements.find(el => el.tag === "button" && el.id === "exportFilingsMarkdownButton");
  assert.ok(exportBtn);

  exportBtn.click();
  assert.equal(downloads.length, 1);
  assert.deepEqual(revoked, ["blob:verified-export"]);

  const anchor = createdElements.find(el => el.tag === "a" && el.download);
  assert.ok(anchor);
  assert.match(anchor.download, /^sec-filings-AAPL-\d{4}-\d{2}-\d{2}\.md$/);

  const md = downloads[0].text;
  assert.doesNotMatch(md, /LEAKED_RAW_SEC/);
  assert.match(md, /> Line 1 <script>literal\(\)<\/script>\n> Line 2 \$8\.8 billion/);
  assert.ok(md.includes(`EDGAR Filing: ${filingUrl}`));
  assert.doesNotMatch(md, /evil\.sec\.gov\.example/);
});
