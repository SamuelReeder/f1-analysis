import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";
import AxeBuilder from "@axe-core/playwright";
import type { Dataset } from "../src/types";

const simulation = JSON.parse(readFileSync(new URL("../src/simulation.json", import.meta.url), "utf8"));
let release: Dataset;

test.beforeEach(async ({ request }) => {
  const pointer = await (await request.get("data/latest.json")).json();
  release = await (await request.get("data/" + pointer.url)).json();
});

test("homepage opens Overall with four main destinations and no legacy preview", async ({ page }) => {
  const requests: string[] = [];
  page.on("request", r => requests.push(r.url()));
  await page.goto("./");
  await expect(page.getByRole("navigation", { name: "Main navigation" }).getByRole("link"))
    .toHaveText(["Drivers", "Cars", "Head to head", "Methodology"]);
  await expect(page.getByRole("link", { name: "Overall" })).toHaveAttribute("aria-current", "page");
  expect(requests.some(url => url.includes("overall_preview"))).toBe(false);
  await expect(page.getByText("Back to briefing")).toHaveCount(0);
  await page.getByRole("link", { name: "Qualifying pace" }).click();
  await expect(page.locator(".rank-table")).toBeVisible();
  await page.goBack();
  await expect(page.getByRole("link", { name: "Overall" })).toHaveAttribute("aria-current", "page");
});

for (const [path, target] of [
  ["briefing/qualifying", "Qualifying pace"], ["briefing/cars", "Qualifying pace"],
  ["briefing/race", "Race pace"], ["briefing/evidence", "Track record"],
  ["briefing/overall", "Overall"], ["briefing/simulation", "Overall"],
]) {
  test(`old bookmark ${path} opens ${target}`, async ({ page }) => {
    await page.goto("./#" + path);
    await expect(page.getByRole("link", { name: target, exact: true })).toHaveAttribute("aria-current", "page");
    if (path === "briefing/cars") await expect(page.getByRole("heading", { name: "Cars", level: 1 })).toBeVisible();
  });
}

test("filtering keeps field rank and point scales, including accent-free queries", async ({ page }) => {
  test.skip(release.meta.data_as_of.event_id !== simulation.data_as_of.event_id);
  await page.goto("./");
  const rows = page.locator(".pilot");
  await expect(rows).toHaveCount(simulation.standings.length);
  const target = rows.nth(4);
  const label = await target.locator(".pilot-name span").last().evaluate(e => e.firstChild!.textContent!);
  const bar = await target.locator(".point-track i").getAttribute("style");
  await page.getByRole("searchbox").fill(label.normalize("NFD").replace(/\p{M}/gu, ""));
  await expect(rows).toHaveCount(1);
  await expect(rows.locator(".place")).toHaveText("05");
  await expect(rows.locator(".point-track i")).toHaveAttribute("style", bar!);
  await expect(page.locator(".profile h2")).toHaveText(label);
  await page.getByRole("searchbox").fill("no such driver");
  await page.getByRole("button", { name: "Clear search" }).click();
  await expect(rows).toHaveCount(simulation.standings.length);
});

for (const width of [1360, 390, 320]) {
  test(`driver contributions, team fit and chart scales at ${width}px`, async ({ page }) => {
    test.skip(release.meta.data_as_of.event_id !== simulation.data_as_of.event_id);
    await page.setViewportSize({ width, height: 860 });
    await page.goto("./#drivers/overall");
    const row = simulation.standings[1];
    const driver = release.drivers.find(d => d.id === row.driver_id)!;
    const button = page.getByRole("button", { name: "Inspect " + driver.name });
    await button.press("Enter");
    const profile = page.getByRole("region", { name: "Driver breakdown" });
    await expect(profile.locator("h2")).toHaveText(driver.name);
    await expect(profile.locator(".trait-chart dt")).toHaveCount(6);
    await expect(profile).toContainText(row.points_per_race.toFixed(2));
    await expect(profile).toContainText(Math.abs(row.shapley.race_pace).toFixed(2));
    await page.getByRole("button", { name: "Current team", exact: true }).click();
    const next = simulation.standings_in_team.find((r: { driver_id: string }) => r.driver_id === driver.id);
    await expect(profile).toContainText(next.points_per_race.toFixed(2));
    await expect(profile.locator("h2")).toHaveText(driver.name);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    const audit = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze();
    expect(audit.violations.map(v => v.id)).toEqual([]);
    if (width < 930) {
      await button.click();
      await expect(profile).toHaveCount(0);
    }
  });
}

for (const mismatch of ["event", "field"]) {
  test(`incompatible ${mismatch} never exposes an earlier ranking`, async ({ page }) => {
    if (mismatch === "event") release.meta.data_as_of.event_id = "other";
    else release.drivers[0].id = "other";
    await page.route("**/data/releases/*.json", route => route.fulfill({ json: release }));
    await page.goto("./");
    await expect(page.getByRole("heading", { name: "Overall rankings unavailable" })).toBeVisible();
    await expect(page.getByRole("table")).toHaveCount(0);
    await page.getByRole("link", { name: "See qualifying pace" }).click();
    await expect(page.locator(".rank-table")).toBeVisible();
  });
}

test("car comparison survives reload and back navigation", async ({ page }) => {
  await page.goto("./#compare/cars");
  await expect(page.getByLabel("FIRST CAR")).toHaveValue(release.cars[0].id);
  await page.reload();
  await page.getByRole("button", { name: "Drivers", exact: true }).click();
  await expect(page.getByLabel("FIRST DRIVER")).toBeVisible();
  await page.goBack();
  await expect(page.getByLabel("SECOND CAR")).toHaveValue(release.cars[1].id);
});
