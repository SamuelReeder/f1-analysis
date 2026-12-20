import { useState, type CSSProperties } from "react";
import snapshot from "../simulation.json";
import { color, date, pct, signed } from "../lib";
import type { Dataset } from "../types";
import { performanceScale, PerformanceKey } from "../performance";

const traits = {
  qualifying: "Qualifying", race_pace: "Race pace", tyre_management: "Tyre management",
  racecraft: "Racecraft", wet_weather: "Wet weather", execution: "Execution",
};

export default function Simulation({ data }: { data: Dataset }) {
  const [inTeam, setInTeam] = useState(false);
  const [open, setOpen] = useState("");
  const rows = inTeam ? snapshot.standings_in_team : snapshot.standings;
  const field = new Map(data.drivers.map(driver => [driver.id, driver]));
  const scale = performanceScale(rows.map(r => r.points_per_race));
  const { data_as_of: event, scenario, test } = snapshot;
  if (data.meta.data_as_of.event_id !== event.event_id || field.size !== rows.length ||
      rows.some(row => !field.has(row.driver_id))) {
    return <section><h1>All-around simulation unavailable</h1>
      <p>The six-trait snapshot does not match this field. <a href="#drivers">See current pace</a></p></section>;
  }
  return <section className="briefing-stage">
    <header className="briefing-heading">
      <p className="eyebrow">Equal machinery · Simulation</p>
      <h1>All-around drivers</h1>
      <p className="briefing-source">{event.race_name} · {date(event.date)}</p>
      <p className="briefing-description">{scenario.n_seasons.toLocaleString()} seasons × {scenario.n_races} races · Six driving traits</p>
    </header>
    <div className="grid-tools">
      <div className="switcher">
        <button aria-pressed={!inTeam} onClick={() => setInTeam(false)}>Portable skill</button>
        <button aria-pressed={inTeam} onClick={() => setInTeam(true)}>Current team</button>
      </div>
      <span className="unit-guide">Select a driver for their points breakdown</span>
    </div>
    <table className="briefing-ranking briefing-overall-table simulation" aria-label="All-around simulation">
      <thead><tr><th scope="col">Driver</th><th scope="col">Pts / GP</th><th scope="col">Title odds</th><th scope="col">90% rank range</th></tr></thead>
      <tbody>{rows.map((row, i) => {
        const driver = field.get(row.driver_id)!;
        const active = open === driver.id;
        return <tr className="briefing-ranking-row" key={driver.id}
          style={{ "--performance-color": scale(row.points_per_race) } as CSSProperties}>
          <th scope="row">
            <button className="entrant" aria-expanded={active} onClick={() => setOpen(active ? "" : driver.id)}>
              <span className="pos">{String(i + 1).padStart(2, "0")}</span>
              <span className="identity" style={{ borderColor: color(driver.lineage) }}>
                <strong>{driver.name}</strong><small>{driver.team}</small>
              </span><span aria-hidden="true">{active ? "−" : "+"}</span>
            </button>
            {active && <div className="row-stats">{(Object.keys(traits) as (keyof typeof traits)[]).map(key =>
              <div key={key}>{traits[key]} <b>{signed(row.shapley[key], 2)}</b></div>)}</div>}
          </th>
          <td className="performance-value">{row.points_per_race.toFixed(2)}</td>
          <td>{pct(row.p_title)}</td><td>{row.rank_lo}–{row.rank_hi}</td>
        </tr>;
      })}</tbody>
    </table>
    <PerformanceKey points />
    <p className="briefing-takeaway">Everyone gets the same car and mechanical reliability. {inTeam ? "Current team retains each driver’s estimated team fit." : "Portable skill removes team fit."} Title chances and rank ranges describe simulated seasons. Trait contributions estimate points per race relative to average using a separate simulation sample, so totals can differ.</p>
    <p className="briefing-units">Across {test.n_races} historical races, the model’s mean finishing-order log score changed by {signed(test.mean_diff_per_race)} per race against grid plus qualifying (95% interval {signed(test.ci95[0])} to {signed(test.ci95[1])}). This tests finishing-order predictions. Equal-car seasons are hypothetical.</p>
  </section>;
}
