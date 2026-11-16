import { chromium, expect } from "@playwright/test";
import fs from "node:fs/promises";
import path from "node:path";

const root = path.resolve("../.."),
  out = path.join(root, "reports/model_atlas");
await fs.mkdir(out, { recursive: true });
const browser = await chromium.launch({ channel: "msedge", headless: true });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
const errors = [],
  tests = [];
page.on("pageerror", (e) => errors.push(e.message));
async function passed(name) {
  tests.push(name);
  console.log("PASS", name);
}
try {
  await page.goto("http://127.0.0.1:8876");
  await page.getByRole("button",{name:"参考图册",exact:true}).click();
  await expect(page.getByTestId("status")).toContainText("与当前代码一致", {
    timeout: 90000,
  });
  await expect(page.locator(".react-flow__node")).toHaveCount(7);
  await passed("verified source and graph load");
  await page.screenshot({
    path: path.join(out, "prediction.png"),
    fullPage: true,
  });
  await page.getByRole("button", { name: "展开专家", exact: true }).click();
  await expect(page.locator(".react-flow__node")).toHaveCount(11);
  await page.locator(".react-flow__node").filter({ hasText: "专家 1" }).click();
  await expect(page.locator(".detail")).toContainText("Conv1d");
  await expect(page.locator(".detail")).toContainText("模块输入");
  await passed("expert expansion and actual module details");
  await page.getByRole("button", { name: "定位源码 ↗", exact: true }).click();
  await expect(page.locator(".code-view")).toContainText("class TextCNN");
  await passed("source navigation");
  for (const title of [
    "真假分类",
    "保留领域信息",
    "抑制领域信息",
    "路由一致性",
    "预测一致性",
    "专家专门化",
  ]) {
    await page.locator(".loss-button").filter({ hasText: title }).click();
    await expect(page.locator(".detail")).toContainText("实际 autograd 连接");
    await expect(page.locator(".detail .katex-error")).toHaveCount(0);
  }
  await passed("all six loss formulas and gradient groups");
  await page.locator(".loss-button").filter({ hasText: "预测一致性" }).click();
  await expect(page.locator(".react-flow__node")).toHaveCount(12);
  await page.waitForTimeout(400);
  await page.screenshot({
    path: path.join(out, "prediction-loss.png"),
    fullPage: true,
  });
  for (const [button, extension] of [
    ["导出 SVG", "svg"],
    ["Draw.io", "drawio"],
  ]) {
    const promise = page.waitForEvent("download");
    await page.getByRole("button", { name: button, exact: true }).click();
    const download = await promise;
    await download.saveAs(path.join(out, `export.${extension}`));
    const xml = await fs.readFile(
      path.join(out, `export.${extension}`),
      "utf8",
    );
    const ok = await page.evaluate(
      (xml) =>
        !new DOMParser()
          .parseFromString(xml, "text/xml")
          .querySelector("parsererror"),
      xml,
    );
    expect(ok).toBeTruthy();
  }
  await passed("SVG and Draw.io exports are valid XML");
  await page.getByRole("button", { name: /实际模块树/ }).click();
  await expect(page.locator(".module-list")).toContainText("mask_net.0");
  await passed("actual module tree");
  const legacy = await page.request.get(
    "http://127.0.0.1:8876/legacy/docs/architecture/index.html",
  );
  expect(legacy.ok()).toBeTruthy();
  const html = await legacy.text(),
    svg = html.match(/"svg":\s*"([^"]+)"/)[1];
  expect(
    (
      await page.request.get(
        new URL(
          svg,
          "http://127.0.0.1:8876/legacy/docs/architecture/index.html",
        ).href,
      )
    ).ok(),
  ).toBeTruthy();
  await passed("original atlas and image links preserved");
  await page.getByRole("button", { name: /预测流程/ }).click();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(out, "mobile.png"), fullPage: true });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBeTruthy();
  await passed("390px layout has no page overflow");
  await page.setViewportSize({ width: 1920, height: 1080 });
  const status = await (
    await page.request.get("http://127.0.0.1:8876/api/status")
  ).json();
  await page.route("**/api/status", (r) =>
    r.fulfill({ json: { ...status, stale: true } }),
  );
  await expect(page.getByTestId("status")).toContainText("代码已变化");
  await expect(
    page.getByRole("button", { name: "导出 SVG", exact: true }),
  ).toBeDisabled();
  await passed("stale code disables export");
  await page.unroute("**/api/status");
  const model = await (
    await page.request.get("http://127.0.0.1:8876/api/model")
  ).json();
  await page.route("**/api/status", (r) =>
    r.fulfill({
      json: {
        ...status,
        generated_at: "review-test",
        model_status: "review_required",
      },
    }),
  );
  await page.route("**/api/model", (r) =>
    r.fulfill({
      json: {
        ...model,
        status: "review_required",
        alerts: ["新增损失需要审核"],
      },
    }),
  );
  await expect(page.getByTestId("status")).toContainText("语义待核验");
  await expect(page.locator(".react-flow")).toHaveCount(0);
  await expect(page.locator(".loss-button").first()).toBeDisabled();
  await passed("unreviewed semantics hide narrative graph");
  await page.unroute("**/api/status");
  await page.unroute("**/api/model");
  await page.route("**/api/status", (r) =>
    r.fulfill({
      json: { ...status, generated_at: "failed-test", model_status: "failed" },
    }),
  );
  await page.route("**/api/model", (r) =>
    r.fulfill({
      json: {
        status: "failed",
        alerts: ["shape mismatch"],
        error: "shape mismatch",
      },
    }),
  );
  await expect(page.locator(".error-panel")).toContainText("shape mismatch");
  await passed("failed probe displays actionable error");
  await page.unroute("**/api/status");
  await page.unroute("**/api/model");
  await page.route("**/api/status", (r) => r.abort());
  await expect(page.getByTestId("status")).toContainText("服务未连接");
  await expect(
    page.getByRole("button", { name: "导出 SVG", exact: true }),
  ).toBeDisabled();
  await passed("disconnected watcher blocks export");
  expect(errors).toEqual([]);
  await passed("no browser runtime errors");
  await fs.writeFile(
    path.join(out, "ui_tests.json"),
    JSON.stringify({ passed: tests.length, tests, errors }, null, 2),
  );
} finally {
  await browser.close();
}
