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
  const task = await context.createTask("BRK.B", "offline");
  context.renderResult(await context.pollTask(task.id, "offline"));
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
    apiKeyInput: {value: "offline"},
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
