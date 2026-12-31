const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");

const script = readFileSync(join(__dirname, "../index.html"), "utf8")
  .match(/<script>([\s\S]*?)<\/script>/)[1];
const filingUrl = "https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/msft-20260630.htm";

function element(tag) {
  return {
    tag, value: "", children: [],
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
    addEventListener(event, handler) { this[event] = handler; }
  };
}

function boot(fetcher) {
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, element(id));
    return elements.get(id);
  };
  get("analysisMode").hidden = true;
  const context = vm.createContext({
    crypto: require("node:crypto").webcrypto,
    AbortController,
    setTimeout,
    clearTimeout,
    document: {getElementById: get, createElement: element}, fetch: fetcher});
  vm.runInContext(script, context);
  return {context, get};
}

const json = payload => ({ok: true, text: async () => JSON.stringify(payload)});

test("discovery hides SEC controls when disabled", async () => {
  const {context, get} = boot(async url => {
    assert.match(url, /\/\.well-known\/agent\.json$/);
    return json({skills: [{id: "price"}]});
  });
  await context.discoverMode();
  assert.equal(get("analysisMode").hidden, true);
});

test("SEC reuses POST and polling without X-API-Key and publishes literal citation text", async () => {
  let release;
  const sendGate = new Promise(resolve => { release = resolve; });
  const payload = {
    synthesis: {mode: "filings_qa"}, reply: 'Answer <script>malicious()</script>',
    data: {filings: {schema_version: "filings-v1", status: "answered", snapshot_id: "test",
      filters_applied: {as_of: "2026-07-29", as_of_operator: "=="},
      citations: [
        {ref_id: "SEC-1", ticker: "MSFT", form: "10-K", fiscal_period: "FY2026", period_end: "2026-06-30",
          filing_date: "2026-07-29", section: "MD&A", quote: '<img src=x onerror="malicious()">', citation_url: filingUrl},
        {ref_id: "SEC-2", quote: "literal", citation_url: "javascript:malicious()"}
      ]}}
  };
  const {context, get} = boot(async (url, options = {}) => {
    if (url.endsWith("agent.json")) return json({skills: [{id: "filings_qa"}]});
    const headerNames = Object.keys(options.headers || {}).map(k => k.toLowerCase());
    assert.ok(!headerNames.includes("x-api-key"));
    if (options.method === "POST") {
      const body = JSON.parse(options.body);
      assert.equal(body.message.parts[0].text, "Question about Microsoft?");
      assert.deepEqual(body.metadata, {source: "index.html", mode: "filings_qa", filters: {
        ticker: "MSFT", periods: ["FY2026", "FY2027-Q1"], as_of: "2026-07-29", as_of_operator: "=="
      }});
      await sendGate;
      return json({id: "task"});
    }
    assert.match(url, /\/tasks\/task$/);
    return json({status: "completed", artifacts: [{data: payload}]});
  });
  await context.discoverMode();
  assert.equal(get("analysisMode").hidden, false);
  get("modeInput").value = "filings_qa";
  get("modeInput").change();
  assert.equal(get("tickerInput").required, false);
  assert.equal(get("filingsQuestion").required, true);
  get("filingsQuestion").value = " Question about Microsoft? ";
  get("filingsTicker").value = "msft";
  get("filingsPeriod").value = "FY2026";
  get("filingsOtherPeriod").value = "FY2027-Q1";
  get("filingsAsOf").value = "2026-07-29";
  get("filingsOperator").value = "==";
  const pending = get("analysisForm").submit({preventDefault() {}});
  assert.equal(get("output").className, "loading-state");
  assert.equal(get("modeInput").disabled, true);
  release();
  await pending;
  const result = get("output").children[0];
  assert.equal(get("modeInput").disabled, false);
  assert.equal(result.children[1].textContent, payload.reply);
  assert.match(result.children[4].children[0].textContent, /SEC-1.*FY2026/);
  assert.match(result.children[4].children[1].textContent, /2026-07-29/);
  assert.equal(result.children[4].children[3].textContent, payload.data.filings.citations[0].quote);
  assert.equal(result.children[4].children[4].href, filingUrl);
  assert.equal(result.children[5].children.filter(child => child.tag === "a").length, 0);
});

test("filings status and SEC link allowlist", () => {
  const {context, get} = boot(async () => json({skills: []}));
  for (const [status, label] of [["refused", "Insufficient Filing Evidence"], ["clarify", "Clarification Needed"]]) {
    context.renderResult({artifacts: [{data: {
      synthesis: {mode: "filings_qa"}, reply: "A literal response",
      data: {filings: {schema_version: "filings-v1", status, citations: []}}
    }}]});
    assert.equal(get("output").children[0].children[0].textContent, label);
  }
  context.renderResult({artifacts: [{data: {status: "failed", synthesis: {mode: "filings_qa"}, reply: "Timed out"}}]});
  assert.equal(get("output").className, "error-state");
  for (const href of [filingUrl.replace("https:", "http:"), filingUrl.replace("www.sec.gov", "sec.gov:443"),
                      filingUrl.replace("www.sec.gov", "user@www.sec.gov"), filingUrl + "?next=external",
                      filingUrl.replace("www.sec.gov", "www.sec.gov.example")]) {
    assert.equal(context.safeSecUrl(href), null);
  }
});
