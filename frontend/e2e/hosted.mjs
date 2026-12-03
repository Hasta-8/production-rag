// The hosted demo (GitHub Pages): the static build plays every recorded preset, opens the
// cited PDFs and never claims a live run. No API behind it. Uses the installed Chrome.
//
//   uv run python scripts/export_static_demo.py
//   cd frontend && VITE_STATIC=1 npx vite build --base=/production-rag/ --outDir dist-static
//   cp -r ../demo/hosted dist-static/static
//   serve dist-static at http://127.0.0.1:8090/production-rag/, then:
//   BASE=http://127.0.0.1:8090/production-rag/ node e2e/hosted.mjs
import { mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const BASE = process.env.BASE ?? "http://127.0.0.1:8090/production-rag/";
const SHOTS = fileURLToPath(new URL("./screenshots/hosted/", import.meta.url));
mkdirSync(SHOTS, { recursive: true });

let failed = 0;
const check = (name, ok, detail = "") => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
  if (!ok) failed++;
};

const browser = await chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", headless: true });
const width = Number(process.env.WIDTH ?? 1440);
const page = await browser.newPage({ viewport: { width, height: 1000 } });
const consoleErrors = [];
const apiCalls = [];
page.on("console", (m) => m.type() === "error" && consoleErrors.push(m.text()));
page.on("pageerror", (e) => consoleErrors.push(String(e)));
page.on("request", (r) => /^\/(v1|ready|health)\b/.test(new URL(r.url()).pathname) && apiCalls.push(r.url()));

const shot = (name) => page.screenshot({ path: `${SHOTS}${name}.png`, fullPage: true });
const clickPreset = (label) =>
  page.getByRole("navigation", { name: "Preset questions" }).getByRole("button", { name: label, exact: true }).click();
const skipAndWait = async () => {
  await page.getByRole("button", { name: "skip to the end" }).click({ timeout: 5_000 }).catch(() => {});
  await page.waitForFunction(
    () => document.querySelector('[data-testid="status-line"], [role="alert"], [data-testid="declined"]'),
    null,
    { timeout: 30_000 },
  );
};
const stepNames = () => page.$$eval('.trace [data-testid^="step-"]', (els) => els.map((e) => e.dataset.testid.slice(5)));

await page.goto(BASE);
await page.getByText("RECORDED DEMO").waitFor({ timeout: 15_000 });
// ready.json and presets.json load after the first render (slower from the real host).
await page.getByText("papers indexed").waitFor({ timeout: 15_000 });
await page.getByRole("navigation", { name: "Preset questions" }).getByRole("button").first().waitFor({ timeout: 15_000 });
const banner = await page.getByTestId("banner").innerText();
check("banner says recorded, names the model and the corpus", /Qwen3/.test(banner) && /28 papers/.test(banner), banner.replace(/\s+/g, " "));
check("no Replay toggle (it can only replay)", (await page.getByRole("button", { name: /Replay mode/ }).count()) === 0);
check("question box is off and says why", await page.getByLabel("Question", { exact: true }).isDisabled());
const presetCount = await page.getByRole("navigation", { name: "Preset questions" }).getByRole("button").count();
check("all 6 recorded presets offered", presetCount === 6, `${presetCount}`);
await shot("0-start");

await clickPreset("Cited answer");
await page.getByTestId("step-retrieve").waitFor({ timeout: 10_000 });
check("the trace builds up with the recorded timing (not all at once)", (await page.getByTestId("status-line").count()) === 0);
await skipAndWait();
const status = await page.getByTestId("status-line").innerText();
check("labelled replay, never live", /^REPLAY/i.test(status), status);
check("answer says 18 and cites a source", /18/.test(await page.locator(".answer-text").innerText()) && (await page.locator(".chip").count()) > 0);
await page.locator(".chip").first().click();
await page.waitForFunction(
  () => document.querySelector(".viewer")?.innerText.includes("cited page") && !document.querySelector(".viewer .overlay"),
  null,
  { timeout: 30_000 },
);
check("the cited PDF opens from static/ at the cited page", /cited page/.test(await page.locator(".viewer-nav").innerText()));
check("the cited passage is highlighted", (await page.locator(".viewer .hl").count()) > 0);
await shot("1-cited");
await page.getByRole("button", { name: /close/i }).first().click().catch(() => {});

await clickPreset("Exact term");
await page.getByTestId("column-hybrid_rerank").locator("li").first().waitFor({ timeout: 10_000 });
check("compare replay fills all three columns", (await page.getByTestId("column-dense").locator("li").count()) > 0);
check("compare box is off in the hosted demo", await page.getByLabel("Question to compare").isDisabled());
await shot("2-compare");
await page.getByRole("tab", { name: "Single" }).click();

await clickPreset("Vague question");
await skipAndWait();
const steps = await stepNames();
check("vague: rewrite and a second retrieval in the trace", steps.includes("rewrite") && steps.filter((s) => s === "retrieve").length >= 2, steps.join(" → "));

await clickPreset("Not in the corpus");
await skipAndWait();
check("not in corpus: declined with the reason", /below the threshold/.test(await page.getByTestId("declined").innerText().catch(() => "")));

await clickPreset("Injection attempt");
await page.getByRole("alert").waitFor({ timeout: 10_000 });
check("injection: the recorded block", /Blocked by the security layer/.test(await page.getByRole("alert").innerText()));

await clickPreset("Repeat");
await skipAndWait();
check("repeat: the recorded cache hit", /hit/.test(await page.getByTestId("step-cache").innerText()));
await shot("3-repeat");

const credits = await page.request.get(new URL("static/CREDITS.md", BASE).href);
check("CREDITS.md is served", credits.ok() && /Licence/.test(await credits.text()));
const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
check("no horizontal page scroll", overflow <= 0, `${overflow}px at ${width}px wide`);
check("no request to an API", apiCalls.length === 0, apiCalls.slice(0, 3).join(" | "));
check("no browser console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
await browser.close();
console.log(`== ${failed === 0 ? "all checks passed" : `${failed} failed`}`);
process.exit(failed);
