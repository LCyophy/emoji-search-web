import { expect, test } from "@playwright/test";

test("中文短句可搜索且页面保持交互", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("link", { name: "表情雷达首页" })).toBeVisible();
  await expect(page.locator(".status-bar strong")).toContainText(/关键词搜索已就绪|混合搜索已就绪/, { timeout: 15_000 });

  await page.getByRole("button", { name: "无语", exact: true }).click();
  await expect(page.locator(".card").first()).toBeVisible();
  await expect(page.locator(".card h3").first()).toContainText("无语");
  await expect(page.locator(".phase-badge")).toContainText(/关键词预览|混合排序已更新/);

  await page.getByRole("button", { name: "我裂开了", exact: true }).click();
  await expect(page.locator(".card").first()).toBeVisible();
});
