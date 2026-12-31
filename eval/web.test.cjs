const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");

test("web sends an explicit symbol and renders an abstention from a failed task", async () => {
  const html = readFileSync(join(__dirname, "../index.html"), "utf8");
  const output = {};
  const context = vm.createContext({
    crypto: require("node:crypto").webcrypto,
    AbortController,
    setTimeout,
    clearTimeout,
    document: {getElementById: id => id === "output" ? output : {addEventListener() {}}},
    fetch: async (_, options) => {
      if (options.method === "POST") {
        const text = JSON.parse(options.body).message.parts[0].text;
        assert.equal(text, "Phân tích cổ phiếu $BRK.B");
        return {ok: true, text: async () => '{"id":"task"}'};
      }
      const data = {reply: "No evidence <test>", synthesis: {mode: "abstain", reason: "no_evidence"}};
      return {ok: true, text: async () => JSON.stringify({status: "failed", artifacts: [{data}]})};
    }
  });
  vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
  const task = await context.createTask("BRK.B");
  context.renderResult(await context.pollTask(task.id, {controller: new AbortController(), deadline: Date.now() + 1000}));
  assert.match(output.innerHTML, /abstain \/ no_evidence/);
  assert.match(output.innerHTML, /No evidence &lt;test&gt;/);
});

test("ticker validation preserves the entire symbol or rejects the submission", async () => {
  const html = readFileSync(join(__dirname, "../index.html"), "utf8");
  let submit;
  const ticker = {};
  const elements = {
    analysisForm: {addEventListener(_, handler) { submit = handler; }},
    tickerInput: ticker,
    output: {}
  };
  let calls = 0;
  const context = vm.createContext({
    crypto: require("node:crypto").webcrypto,
    AbortController,
    setTimeout,
    clearTimeout,
    document: {getElementById: id => elements[id] || {}},
    fetch: () => { calls++; throw new Error("Unexpected network call"); }
  });
  vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
  for (const symbol of ["SHOP.TO", "VNM.VN", "BRK.B", "BRK-B"]) {
    assert.equal(context.parseTicker(symbol.toLowerCase()), symbol);
  }
  for (const invalid of ["SHOP.TOOO", "AAPL MSFT", "AAPL/MSFT", "ABC..B", "TSLA$AMD", "BRK--B"]) {
    ticker.value = invalid;
    await submit({preventDefault() {}});
    assert.match(elements.output.innerHTML, /valid stock ticker/);
  }
  assert.equal(calls, 0);
});

test("Analyze creates a task and polls without sending X-API-Key", async () => {
  const html = readFileSync(join(__dirname, "../index.html"), "utf8");
  assert.doesNotMatch(html, /apiKeyInput|X-API-Key/i);

  let submit;
  const elements = {
    analysisForm: {addEventListener(_, handler) { submit = handler; }},
    tickerInput: {value: "tsla"},
    analyzeButton: {disabled: false, textContent: "Analyze"},
    output: {}
  };
  const requests = [];
  const context = vm.createContext({
    crypto: require("node:crypto").webcrypto,
    AbortController,
    setTimeout,
    clearTimeout,
    document: {getElementById: id => elements[id] || {}},
    fetch: async (url, options = {}) => {
      requests.push({url, options});
      if (options.method === "POST") {
        return {ok: true, text: async () => JSON.stringify({id: "task-123"})};
      }
      return {
        ok: true,
        text: async () => JSON.stringify({
          id: "task-123",
          status: "completed",
          artifacts: [{data: {reply: "TSLA synthesis ready", status: "completed"}}]
        })
      };
    }
  });

  vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
  await submit({preventDefault() {}});

  assert.equal(requests.length, 2);
  assert.match(requests[0].url, /\/tasks$/);
  assert.equal(requests[0].options.method, "POST");
  assert.match(requests[1].url, /\/tasks\/task-123$/);
  for (const req of requests) {
    const headerNames = Object.keys(req.options.headers || {}).map(name => name.toLowerCase());
    assert.ok(!headerNames.includes("x-api-key"));
  }
  assert.equal(elements.tickerInput.value, "TSLA");
  assert.equal(elements.analyzeButton.disabled, false);
  assert.equal(elements.analyzeButton.textContent, "Analyze");
  assert.match(elements.output.innerHTML, /TSLA synthesis ready/);
});

test("SSE streaming updates agent progress, renders SVG price chart, and reuses sessionId", async () => {
  const html = readFileSync(join(__dirname, "../index.html"), "utf8");
  let submit;
  const elements = {
    analysisForm: {addEventListener(_, handler) { submit = handler; }},
    tickerInput: {value: "AAPL"},
    analyzeButton: {disabled: false, textContent: "Analyze"},
    output: {},
    sessionBar: {hidden: true},
    sessionContextPill: {textContent: ""}
  };

  const createdBodies = [];
  const sseUrls = [];
  class MockEventSource {
    constructor(url) {
      sseUrls.push(url);
      this.listeners = {};
      setTimeout(() => {
        this.emit("agent", {agent_name: "price_agent", status: "success", latency_ms: 145});
        this.emit("status", {
          task_id: "task-sse-1",
          status: "completed",
          output: {
            status: "completed",
            resolved_ticker: "AAPL",
            reply: "Verdict: HOLD\nEvidence:\n- price_agent: AAPL ok",
            synthesis: {mode: "llm", final_verdict: "HOLD"},
            agent_results: [
              {
                agent_name: "price_agent",
                status: "success",
                data: {
                  tool_result: {
                    status: "success",
                    data: {
                      symbol: "AAPL",
                      snapshot: {symbol: "AAPL", price: 210.5, currency: "USD", change_percent: 1.2, timestamp: "2026-05-26"},
                      technicals: {ema20: 205.2, ema50: 199.8, rsi14: 58.4, trend_hint: "Uptrend (EMA20 > EMA50)"},
                      series: [
                        {date: "2026-05-20", close: 202.0, ema20: 200.5, ema50: 198.0},
                        {date: "2026-05-26", close: 210.5, ema20: 205.2, ema50: 199.8}
                      ]
                    }
                  }
                }
              }
            ]
          }
        });
      }, 0);
    }
    addEventListener(type, fn) {
      this.listeners[type] = fn;
    }
    emit(type, payload) {
      if (this.listeners[type]) this.listeners[type]({data: JSON.stringify(payload)});
    }
    close() {}
  }

  const context = vm.createContext({
    crypto: require("node:crypto").webcrypto,
    AbortController,
    clearTimeout,
    EventSource: MockEventSource,
    setTimeout,
    clearTimeout,
    document: {getElementById: id => elements[id] || {}},
    fetch: async (url, options = {}) => {
      if (options.method === "POST") {
        createdBodies.push(JSON.parse(options.body));
        return {ok: true, text: async () => JSON.stringify({id: "task-sse-1"})};
      }
      throw new Error("Should not poll when SSE succeeds: " + url);
    }
  });

  vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
  await submit({preventDefault() {}});

  assert.equal(sseUrls.length, 1);
  assert.match(sseUrls[0], /\/tasks\/task-sse-1\/events$/);
  assert.match(elements.output.innerHTML, /class="price-chart-svg"/);
  assert.match(elements.output.innerHTML, /EMA20/);
  assert.match(elements.output.innerHTML, /Ask a follow-up on AAPL/);
  assert.equal(elements.sessionBar.hidden, false);
  assert.equal(elements.sessionContextPill.textContent, "Context: AAPL");

  await context.runMarketFollowUp("latest news");
  assert.equal(createdBodies.length, 2);
  assert.equal(createdBodies[0].sessionId, createdBodies[1].sessionId);
  assert.equal(createdBodies[1].message.parts[0].text, "latest news");

  const oldSession = createdBodies[0].sessionId;
  context.resetSession();
  await context.createTask("MSFT");
  assert.notEqual(createdBodies[2].sessionId, oldSession);
});
