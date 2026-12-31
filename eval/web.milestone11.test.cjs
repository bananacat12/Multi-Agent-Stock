const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {webcrypto} = require("node:crypto");

const script = readFileSync(join(__dirname, "../index.html"), "utf8").match(/<script>([\s\S]*?)<\/script>/)[1];
const json = data => ({ok: true, text: async () => JSON.stringify(data)});
const done = ticker => ({status: "completed", output: {reply: ticker + " result", resolved_ticker: ticker}});
const tick = () => new Promise(resolve => setImmediate(resolve));

function boot(fetch, EventSource, sessionStorage, timers = {}) {
  const elements = {
    analysisForm: {addEventListener(_, handler) { this.submit = handler; }},
    analyzeButton: {},
    tickerInput: {value: "AAPL"},
    sessionBar: {},
    sessionContextPill: {},
    output: {}
  };
  const context = vm.createContext({
    document: {getElementById: id => elements[id] || {}},
    crypto: webcrypto, AbortController, fetch, setTimeout, clearTimeout, EventSource, sessionStorage, ...timers
  });
  vm.runInContext(script, context);
  return {context, elements, submit: () => elements.analysisForm.submit({preventDefault() {}})};
}

function sources() {
  const instances = [];
  class Source {
    constructor() { this.callbacks = {}; this.closed = 0; instances.push(this); }
    addEventListener(kind, handler) { this.callbacks[kind] = handler; }
    close() { this.closed++; }
    emit(kind, data) { this.callbacks[kind]?.({data: JSON.stringify(data)}); }
  }
  return {Source, instances};
}

for (const failure of ["missing", "constructor", "network", "malformed"]) {
  test("stream fallback polls once after " + failure, async () => {
    const {Source, instances} = sources();
    const network = failure === "missing" ? undefined : failure === "constructor"
      ? class {constructor() { throw Error("offline"); }} : Source;
    let polls = 0;
    const {submit, elements} = boot(async (_, options) => {
      if (options.method === "POST") return json({id: "one"});
      polls++;
      return json(done("AAPL"));
    }, network);
    const work = submit();
    await tick();
    if (failure === "network" || failure === "malformed") {
      const source = instances[0];
      if (failure === "malformed") source.callbacks.status({data: "{"});
      source.emit("error");
      source.emit("error");
      assert.equal(source.closed, 1);
    }
    await work;
    assert.equal(polls, 1);
    assert.match(elements.output.innerHTML, /AAPL result/);
  });
}

test("new session closes SSE and ignores callbacks from the abandoned workflow", async () => {
  const {Source, instances} = sources();
  const bodies = [];
  const {context, elements, submit} = boot(async (_, request) => {
    bodies.push(JSON.parse(request.body));
    return json({id: String(bodies.length)});
  }, Source);
  const previous = submit();
  await tick();
  context.resetSession();
  elements.tickerInput.value = "MSFT";
  const current = submit();
  await tick();
  await previous;
  assert.equal(elements.analyzeButton.disabled, true);
  assert.notEqual(bodies[0].sessionId, bodies[1].sessionId);
  instances[1].emit("status", done("MSFT"));
  await current;
  instances[0].emit("status", done("AAPL"));
  instances[0].emit("error");
  assert.equal(instances[0].closed, 1);
  assert.equal(instances[1].closed, 1);
  assert.match(elements.output.innerHTML, /MSFT result/);
  assert.equal(elements.sessionContextPill.textContent, "Context: MSFT");
});

test("new session aborts polling and ignores its delayed response", async () => {
  let oldPoll;
  let oldSignal;
  const {context, elements, submit} = boot(async (url, request) => {
    if (request.method === "POST") {
      return json({id: JSON.parse(request.body).message.parts[0].text.includes("AAPL") ? "old" : "new"});
    }
    if (url.endsWith("/old")) {
      oldSignal = request.signal;
      return new Promise(resolve => { oldPoll = resolve; });
    }
    return json(done("MSFT"));
  });
  const previous = submit();
  await tick();
  context.resetSession();
  assert.equal(oldSignal.aborted, true);
  elements.tickerInput.value = "MSFT";
  await submit();
  oldPoll(json(done("AAPL")));
  await previous;
  assert.match(elements.output.innerHTML, /MSFT result/);
  assert.equal(elements.sessionContextPill.textContent, "Context: MSFT");
});

test("follow-up text stays literal, context comes from planner, and storage reloads", async () => {
  const data = new Map();
  const storage = {getItem: key => data.get(key), setItem: (key, value) => data.set(key, value),
                   removeItem: key => data.delete(key)};
  const requests = [];
  const fetch = async (_, options) => {
    if (options.method === "POST") {
      requests.push(JSON.parse(options.body));
      return json({id: "one"});
    }
    return json(done("AAPL"));
  };
  const first = boot(fetch, undefined, storage);
  await first.submit();
  const second = boot(fetch, undefined, storage);
  assert.equal(second.elements.sessionContextPill.textContent, "Context: AAPL");
  for (const query of ["price", "news", "EMA", "RSI", "gia", "tin", "refresh", "$MSFT"]) {
    await second.context.runMarketFollowUp(query);
    assert.equal(requests.at(-1).message.parts[0].text, query);
    assert.equal(requests.at(-1).sessionId, requests[0].sessionId);
  }
  second.context.resetSession();
  assert.equal(data.size, 0);
});

test("corrupt or unavailable storage starts a fresh secure session", async () => {
  for (const storage of [{getItem: () => "{bad"}, {getItem() {throw Error("disabled");}, setItem() {throw Error("disabled");}}]) {
    const {submit, elements} = boot(async (_, options) => {
      if (options.method === "POST") {
        assert.match(JSON.parse(options.body).sessionId, /^[a-f0-9-]{36}$/);
        return json({id: "one"});
      }
      return json(done("AAPL"));
    }, undefined, storage);
    assert.equal(elements.sessionBar.hidden, true);
    await submit();
    assert.equal(elements.sessionContextPill.textContent, "Context: AAPL");
  }
});

test("deadline closes SSE without a second polling window", async () => {
  const {Source, instances} = sources();
  const timers = new Map();
  const {submit, elements} = boot(async (_, options) => {
    assert.equal(options.method, "POST");
    return json({id: "one"});
  }, Source, undefined, {
    setTimeout(callback, delay) { const id = Symbol(); timers.set(id, {callback, delay}); return id; },
    clearTimeout(id) { timers.delete(id); }
  });
  const work = submit();
  await tick();
  assert.equal(timers.size, 1);
  [...timers.values()][0].callback();
  await work;
  assert.equal(instances[0].closed, 1);
  assert.equal(timers.size, 0);
  assert.match(elements.output.innerHTML, /deadline exceeded/i);
});

test("progress reflects early agent events and a single-agent plan", async () => {
  const {Source, instances} = sources();
  const {submit, elements} = boot(async () => json({id: "one"}), Source);
  const work = submit();
  await tick();
  assert.doesNotMatch(elements.output.innerHTML, /step-running|0ms/);
  instances[0].emit("agent", {agent_name: "price_agent", status: "success", latency_ms: 12});
  instances[0].emit("status", {status: "working", planned_agents: ["price_agent"]});
  assert.match(elements.output.innerHTML, /Price · 12ms/);
  assert.doesNotMatch(elements.output.innerHTML, />News<|>Sentiment</);
  instances[0].emit("status", done("AAPL"));
  await work;
});

test("strict chart rejects malformed points and renders flat data with finite coordinates", () => {
  const {context} = boot();
  const a = {date: "2025-01-01", close: 5, ema20: 5, ema50: 5};
  const b = {...a, date: "2025-01-02"};
  assert.equal(context.renderPriceChart([a]), "");
  for (const close of [NaN, Infinity, null, "", "5", true, 0, -1, Number.MAX_VALUE]) {
    assert.equal(context.renderPriceChart([a, {...b, close}]), "");
  }
  assert.equal(context.renderPriceChart([a, a]), "");
  assert.equal(context.renderPriceChart([a, {...b, date: "2025-02-30"}]), "");
  const flat = context.renderPriceChart([a, b]);
  assert.match(flat, /<path d="M/);
  assert.doesNotMatch(flat, /NaN|Infinity/);
});
