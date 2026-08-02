import { expect, test } from "@playwright/test";

test("全新缓存可离线初始化单线程模型和精确扫描", async ({ page, context }) => {
  await context.clearCookies();
  await page.goto("/");
  await expect(page.locator(".status-bar strong")).toHaveText("混合搜索已就绪", { timeout: 60_000 });
  await expect(page.locator(".metrics").getByText("TypedArray exact scan", { exact: true })).toBeVisible();

  await page.getByRole("textbox", { name: "搜索表情包" }).fill("老板又开始画饼了");
  await page.getByRole("button", { name: "开始搜索 ↗" }).click();
  await expect(page.locator(".phase-badge")).toHaveText("混合排序已更新", { timeout: 30_000 });
  await expect(page.locator(".card").first().getByRole("heading")).toContainText("老板画的饼");
});
