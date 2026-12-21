import { Fragment, useState, useSyncExternalStore, type CSSProperties } from "react";
import { ChevronRight, Search } from "lucide-react";
import snapshot from "../simulation.json";
import { color, date, matchesSearch, pct, signed } from "../lib";
import type { Dataset, Driver, Metric } from "../types";
import RankingHeader from "./RankingHeader";

const compactView = window.matchMedia("(max-width: 930px)");
function subscribe(onChange: () => void) {
  compactView.addEventListener("change", onChange);
  return () => compactView.removeEventListener("change", onChange);
}

const traits = {
  qualifying: "Qualifying", race_pace: "Race pace", tyre_management: "Tyre management",
  racecraft: "Racecraft", wet_weather: "Wet weather", execution: "Execution",
};
type Row = typeof snapshot.standings[number];
const { data_as_of: event, scenario, test } = snapshot;
const both = [...snapshot.standings, ...snapshot.standings_in_team];
// Use fixed scales across both model settings, even while filtering the field.
const ceiling = Math.ceil(Math.max(...both.map(r => r.points_per_race)) / 5) * 5;
const traitLimit = Math.ceil(Math.max(1, ...both.flatMap(r => Object.values(r.shapley).map(Math.abs))));
const width = (points: number) => 100 * points / ceiling + "%";

function Profile({ driver, row, rank, mean }: { driver: Driver; row: Row; rank: number; mean: number }) {
  return <section className="profile panel" aria-label="Driver breakdown">
    <header style={{ "--team": color(driver.lineage) } as CSSProperties}>
      <div><span className="kicker">P{rank} · {driver.team}</span><h2>{driver.name}</h2></div>
      <span className="driver-code" aria-hidden="true">{driver.code}</span>
    </header>
    <dl className="profile-stats">
      <div><dt>Points / GP</dt><dd>{row.points_per_race.toFixed(2)}</dd></div>
      <div><dt>vs average</dt><dd>{signed(row.points_per_race - mean, 2)}</dd></div>
      <div><dt>Title chance</dt><dd>{pct(row.p_title)}</dd></div>
    </dl>
    <figure>
      <figcaption>Where the points come from</figcaption>
      <p>Estimated points gained or lost per GP against an average driver in each skill.</p>
      <dl className="trait-chart">
        {(Object.keys(traits) as (keyof typeof traits)[]).map(key => {
          const amount = row.shapley[key];
          return <div key={key} className={amount < 0 ? "loss" : "gain"}>
            <dt>{traits[key]}</dt>
            <dd><span className="trait-track" aria-hidden="true">
              <i style={{ width: 50 * Math.abs(amount) / traitLimit + "%" }} />
            </span>{signed(amount, 2)}</dd>
          </div>;
        })}
      </dl>
      <div className="trait-axis" aria-hidden="true"><span>−{traitLimit}</span><span>0</span><span>+{traitLimit}</span></div>
    </figure>
    <p className="profile-note">The six estimates use a separate simulation sample, so their sum can differ slightly from the points gap.</p>
    <a className="method-link" href="#methodology">How the simulation works <ChevronRight size={15}/></a>
  </section>;
}

export default function Simulation({ data, metric, setMetric }: {
  data: Dataset; metric: Metric; setMetric: (value: Metric) => void;
}) {
  const compact = useSyncExternalStore(subscribe, () => compactView.matches);
  const [selection, setSelection] = useState("");
  const [query, setQuery] = useState("");
  const portable = metric === "portable";
  const rows = portable ? snapshot.standings : snapshot.standings_in_team;
  const field = new Map(data.drivers.map(d => [d.id, d]));
  if (data.meta.data_as_of.event_id !== event.event_id || field.size !== rows.length ||
      rows.some(row => !field.has(row.driver_id))) {
    return <><RankingHeader kind="drivers" discipline="overall" /><section className="panel unavailable"><h2>Overall rankings unavailable</h2>
      <p>The six-trait simulation does not match the latest field. <a href="#drivers">See qualifying pace</a></p>
    </section></>;
  }
  const mean = rows.reduce((sum, r) => sum + r.points_per_race, 0) / rows.length;
  const shown = rows.map((row, index) => ({ row, driver: field.get(row.driver_id)!, rank: index + 1 }))
    .filter(({ driver }) => matchesSearch([driver.name, driver.team, driver.code], query));
  const selected = shown.find(r => r.driver.id === selection) ?? shown[0];
  return <>
    <RankingHeader kind="drivers" discipline="overall" action={
      <span className="cutoff">Through {event.race_name} · {date(event.date)}</span>
    } />
    <div className="summary-line">
      <div><h2>Equal-car rankings</h2>
        <p>Points per Grand Prix across {scenario.n_seasons.toLocaleString("en-US")} simulated seasons with identical cars and reliability.</p>
      </div>
      <div className="mode-control">
        <div className="segmented">
          <button aria-pressed={portable} onClick={() => setMetric("portable")}>Portable skill</button>
          <button aria-pressed={!portable} onClick={() => setMetric("headline")}>Current team</button>
        </div>
        <p>{portable ? "Team fit removed" : "Team fit included"}</p>
      </div>
    </div>
    <div className="standings-layout">
      <section className="panel standings" aria-label="Overall standings">
        <div className="standings-tools">
          <label className="search"><Search size={16} aria-hidden="true" />
            <input type="search" aria-label="Search drivers" placeholder="Find a driver or team" value={query}
              onChange={e => setQuery(e.target.value)} />
          </label>
          <span className="mean-key">Field average <b>{mean.toFixed(2)}</b></span>
        </div>
        <table aria-label="Simulated driver rankings">
          <thead><tr><th scope="col">Driver</th><th scope="col">Points / GP</th>
            <th scope="col">90% rank range</th></tr></thead>
          <tbody>
            {shown.map(({ row, driver, rank }) => {
              const active = compact ? selection === driver.id : selected.driver.id === driver.id;
              const expanded = compact && active;
              return <Fragment key={driver.id}>
                <tr className={active ? "pilot current" : "pilot"} onClick={() => setSelection(expanded ? "" : driver.id)}>
                  <th scope="row">
                    <button className="pilot-name" aria-label={`Inspect ${driver.name}`}
                      aria-pressed={compact ? undefined : active} aria-expanded={compact ? expanded : undefined}>
                      <span className="place">{String(rank).padStart(2, "0")}</span>
                      <span style={{ borderColor: color(driver.lineage) }}>{driver.name}<small>{driver.team}</small></span>
                    </button>
                  </th>
                  <td><div className="point-value">
                    <span className="point-track" aria-hidden="true">
                      <i style={{ width: width(row.points_per_race) }} /><b style={{ left: width(mean) }} />
                    </span>{row.points_per_race.toFixed(2)}
                  </div></td>
                  <td><div className="rank-span">
                    <span aria-hidden="true"><i style={{
                      left: 100 * (row.rank_lo - 1) / rows.length + "%",
                      width: 100 * (row.rank_hi - row.rank_lo + 1) / rows.length + "%",
                    }} /></span>
                    {row.rank_lo}–{row.rank_hi}<ChevronRight size={14} aria-hidden="true" />
                  </div></td>
                </tr>
                {expanded && <tr className="inline-profile"><td colSpan={3}>
                  <Profile driver={driver} row={row} rank={rank} mean={mean} />
                </td></tr>}
              </Fragment>;
            })}
          </tbody>
        </table>
        {!shown.length && <p className="no-match">No matching drivers. <button className="button" onClick={() => setQuery("")}>Clear search</button></p>}
        <p className="rank-note">The range covers the middle 90% of simulated championship finishes. A wider line means more uncertainty.</p>
      </section>
      {!compact && selected && <div className="desktop-profile" aria-live="polite">
        <Profile {...selected} mean={mean} />
      </div>}
    </div>
  </>;
}

export function SimulationMethod() {
  return <section className="panel sim-method">
    <h2>How Overall works</h2>
    <p>Every driver gets the same car and reliability across {scenario.n_seasons.toLocaleString("en-US")} simulated {scenario.n_races}-race seasons. Qualifying sets the grid. The race model combines dry pace, tyre management, racecraft, wet-weather pace and execution. Racecraft includes starts and close racing. Execution accounts for consistency and avoidable errors.</p>
    <p>To estimate a skill’s contribution, the model compares simulated points with that skill set to the driver’s level or the field average, averaging over combinations of the other skills. This shares the credit for interactions between skills.</p>
    <p>Across {test.n_races} historical races, the model’s mean finishing-order log score differed from the grid and qualifying baseline by {signed(test.mean_diff_per_race)} per race (95% interval {signed(test.ci95[0])} to {signed(test.ci95[1])}). Higher scores indicate better predictions. Equal-car seasons remain hypothetical.</p>
    <p>Snapshot through {event.race_name}, {date(event.date)}. This simulation updates separately from pace ratings.</p>
  </section>;
}
