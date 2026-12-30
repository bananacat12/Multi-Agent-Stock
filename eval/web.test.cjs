const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");

test("web sends an explicit symbol and renders an abstention from a failed task", async () => {
  const html = readFileSync(join(__dirname, "../index.html"), "utf8");
  const output = {};
  const context = vm.createContext({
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
  context.renderResult(await context.pollTask(task.id));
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
