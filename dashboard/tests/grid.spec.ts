import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";
const simulation = JSON.parse(readFileSync(new URL("../src/simulation.json", import.meta.url), "utf8"));

test("search retains the field position and expands uncertainty", async ({ page }) => {
  await page.goto("./#briefing/qualifying");
  const rows = page.locator(".briefing-ranking-row");
  const name = await rows.nth(4).locator("strong").innerText();
  await page.getByRole("searchbox").fill(name);
  await expect(rows).toHaveCount(1);
  await expect(rows.locator(".pos")).toHaveText("05");
  await rows.locator("button").click();
  await expect(rows).toContainText("Gap to best median");
  await page.getByRole("button", { name: "Portable skill" }).click();
  await expect(page.locator(".briefing-description")).toContainText("team fit removed");
});

test("simulation respects event cutoff and both team-fit modes", async ({ page, request }) => {
  const pointer = await (await request.get("data/latest.json")).json();
  const release = await (await request.get("data/" + pointer.url)).json();
  await page.goto("./#briefing/simulation");
  if (release.meta.data_as_of.event_id === simulation.data_as_of.event_id) {
    const rows = page.locator(".simulation tbody tr");
    await expect(rows).toHaveCount(simulation.standings.length);
    await rows.first().locator("button").click();
    await expect(rows.first()).toContainText("Racecraft");
    await page.getByRole("button", { name: "Current team" }).click();
    await expect(rows.first()).toContainText(simulation.standings_in_team[0].points_per_race.toFixed(2));
  }
  release.meta.data_as_of.event_id = "other";
  await page.route("**/data/releases/*.json", route => route.fulfill({ json: release }));
  await page.reload();
  await expect(page.getByRole("heading", { name: "All-around simulation unavailable" })).toBeVisible();
  await page.goto("./#briefing/overall");
  await expect(page.locator(".briefing-preview-notice")).toHaveCount(0);
});
