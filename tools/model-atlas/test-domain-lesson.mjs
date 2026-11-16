import { chromium, expect } from "@playwright/test";
import fs from "node:fs/promises";
import path from "node:path";
const out = path.resolve("../../reports/model_atlas");
const browser = await chromium.launch({ channel: "msedge", headless: true });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
let checks = 0;
try {
  await page.goto("http://127.0.0.1:8876");
  await page.getByRole("button",{name:"参考图册",exact:true}).click();
  await expect(page.getByTestId("status")).toContainText("与当前代码一致", {
    timeout: 90000,
  });
  await page
    .locator(".loss-button")
    .filter({ hasText: "保留领域信息" })
    .click();
  await expect(page.getByTestId("domain-lesson")).toBeVisible();
  await expect(page.getByTestId("sample-penalty")).toHaveText("2.303");
  await expect(page.locator(".domain-bars>div")).toHaveCount(8);
  checks++;
  await page
    .getByRole("button", { name: "很有把握 · 90%", exact: true })
    .click();
  await expect(page.getByTestId("sample-penalty")).toHaveText("0.105");
  await expect(page.getByTestId("batch-mean")).toHaveText("0.439");
  await expect(page.getByTestId("weighted-domain-loss")).toHaveText("0.044");
  checks++;
  await page.locator("#domain-probability").fill("50");
  await expect(page.getByTestId("sample-penalty")).toHaveText("0.693");
  checks++;
  await page.locator("#lesson-schedule").selectOption("0");
  await expect(page.getByTestId("weighted-domain-loss")).toHaveText("0.000");
  await expect(page.locator(".learning-direction")).toContainText(
    "不推动参数更新",
  );
  checks++;
  await page.locator("#lesson-schedule").selectOption("1");
  await page
    .getByRole("button", { name: "不相信正确来源 · 10%", exact: true })
    .click();
  await page.locator(".loss-lesson").evaluate((e) => (e.scrollTop = 0));
  await page.screenshot({
    path: path.join(out, "domain-lesson.png"),
    fullPage: false,
  });
  await page
    .locator(".loss-lesson")
    .evaluate((e) => (e.scrollTop = e.scrollHeight));
  await page.waitForTimeout(100);
  expect(
    await page.locator(".loss-lesson").evaluate((e) => e.scrollTop),
  ).toBeGreaterThan(0);
  await page.screenshot({
    path: path.join(out, "domain-lesson-batch.png"),
    fullPage: false,
  });
  await page.getByRole("button", { name: "结构位置", exact: true }).click();
  await expect(page.locator(".react-flow")).toBeVisible();
  await expect(
    page.getByRole("button", { name: "导出 SVG", exact: true }),
  ).toBeEnabled();
  await page.getByRole("button", { name: "直观计算", exact: true }).click();
  await expect(page.getByTestId("domain-lesson")).toBeVisible();
  checks++;
  await page.locator("summary").filter({ hasText: "分数" }).click();
  await page.locator("summary").filter({ hasText: "再深一层" }).click();
  await expect(page.locator(".loss-lesson .katex-error")).toHaveCount(0);
  await expect(page.locator(".loss-lesson")).toContainText("不会更新模型");
  checks++;
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({
    path: path.join(out, "domain-lesson-mobile.png"),
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBeTruthy();
  checks++;
  const model = await (
    await page.request.get("http://127.0.0.1:8876/api/model")
  ).json();
  const status = await (
    await page.request.get("http://127.0.0.1:8876/api/status")
  ).json();
  await page.route("**/api/status", (r) =>
    r.fulfill({ json: { ...status, generated_at: "lesson-test-3" } }),
  );
  await page.route("**/api/model", (r) =>
    r.fulfill({
      json: {
        ...model,
        signature: model.signature + "demo",
        config: { ...model.config, num_domains: 3 },
        losses: model.losses.map((l) =>
          l.id === "domain_specific" ? { ...l, weight: 0.2 } : l,
        ),
      },
    }),
  );
  await expect(page.locator(".domain-bars>div")).toHaveCount(3);
  checks++;
  await page.unroute("**/api/status");
  await page.unroute("**/api/model");
  await page.route("**/api/status", (r) =>
    r.fulfill({ json: { ...status, generated_at: "lesson-review" } }),
  );
  await page.route("**/api/model", (r) =>
    r.fulfill({
      json: { ...model, status: "review_required", alerts: ["语义待核验"] },
    }),
  );
  await expect(page.getByTestId("domain-lesson")).toHaveCount(0);
  checks++;
  expect(errors).toEqual([]);
  checks++;
  await fs.writeFile(
    path.join(out, "domain_lesson_ui.json"),
    JSON.stringify({ passed: checks, errors }, null, 2),
  );
  console.log(`PASS ${checks} lesson UI checks`);
} finally {
  await browser.close();
}
