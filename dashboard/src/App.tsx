import { useState, useRef, useEffect, useCallback } from "react";
import {
  ArrowRight,
  LoaderCircle,
  RefreshCw,
  TriangleAlert,
} from "lucide-react";
import type {
  Dataset,
  Discipline,
  Metric,
  Release,
  RunStatus,
  View,
} from "./types";
import Rankings from "./views/Rankings";
import Simulation from "./views/Simulation";
import Compare from "./views/Compare";
import Health from "./views/Health";
import Forecasts from "./views/Forecasts";
import MethodologyPage from "./views/MethodologyPage";

const navigation = [
  { id: "drivers", name: "Drivers" },
  { id: "cars", name: "Cars" },
  { id: "compare", name: "Head to head" },
  { id: "methodology", name: "Methodology" },
] as const;
const methods = [
  { id: "methodology", name: "How it works" },
  { id: "forecasts", name: "Track record" },
  { id: "health", name: "Model health" },
] as const;

// Keep bookmarks from the former briefing and race pages working.
const aliases: Record<string, string> = {
  "briefing/qualifying": "drivers", "briefing/cars": "cars",
  "briefing/race": "drivers/race", race: "drivers/race",
  "briefing/evidence": "forecasts",
};
function getRoute(): { view: View; discipline: Discipline; compareCars: boolean } {
  const hash = window.location.hash.slice(1);
  const [page, metric] = (Object.hasOwn(aliases, hash) ? aliases[hash] : hash).split("/");
  const known = [...navigation, ...methods].some(n => n.id === page);
  return {
    view: known ? page as View : "drivers",
    discipline: !known || (page === "drivers" && metric === "overall")
      ? "overall" : metric === "race" ? "race" : "qualifying",
    compareCars: page === "compare" && metric === "cars",
  };
}

export default function App() {
  const [{ view, discipline, compareCars }, setRoute] = useState(getRoute);
  const [data, setData] = useState<Dataset>();
  const [release, setRelease] = useState<Release>();
  const releaseRef = useRef("");
  const [run, setRun] = useState<RunStatus>();
  const [error, setError] = useState("");
  const [checking, setChecking] = useState(false);
  const [checked, setChecked] = useState("");
  const busy = useRef(false);
  const mounted = useRef(true);
  const refresh = useCallback(async () => {
    if (busy.current) return;
    busy.current = true;
    setChecking(true);
    try {
      const get = async (p: string) => {
        const r = await fetch(`${import.meta.env.BASE_URL}data/${p}`, {
          cache: "no-store",
          signal: AbortSignal.timeout(15000),
        });
        if (!r.ok)
          throw new Error("Published data is unavailable. Try again shortly.");
        return r.json();
      };
      const pointer: Release & { schema_version: number } =
        await get("latest.json");
      if (
        pointer.schema_version !== 1 ||
        !/^[a-f0-9]{20}$/.test(pointer.release) ||
        pointer.url !== `releases/${pointer.release}.json`
      )
        throw new Error("This dataset format is not supported.");
      if (pointer.release !== releaseRef.current) {
        const next: Dataset = await get(pointer.url);
        if (
          next.schema_version !== 1 ||
          !next.drivers?.length ||
          !next.cars?.length ||
          !next.meta?.diagnostics?.converged ||
          !next.history ||
          !next.comparisons
        )
          throw new Error(
            "The dataset is incomplete. The previous release is still shown.",
          );
        const race = next.race_pace;
        if (
          race &&
          (race.model !== "total-dry-race-pace-v1" ||
            !race.diagnostics?.converged ||
            race.diagnostics.rhat_max >= 1.05 ||
            !Array.isArray(race.drivers) ||
            !Array.isArray(race.cars) ||
            !race.validation?.metrics?.drivers ||
            !race.validation?.metrics?.cars ||
            (race.drivers.length > 0 &&
              !race.validation.metrics.drivers.passed) ||
            (race.cars.length > 0 && !race.validation.metrics.cars.passed))
        )
          throw new Error(
            "The race dataset is incomplete. The previous release is still shown.",
          );
        if (mounted.current) {
          setData(next);
          releaseRef.current = pointer.release;
          setRelease(pointer);
        }
      }
      const status = await get("status.json");
      if (mounted.current) {
        setRun(status);
        setError("");
        setChecked(new Date().toISOString());
      }
    } catch (e) {
      if (mounted.current)
        setError(
          e instanceof Error ? e.message : "Unable to check for updates.",
        );
    } finally {
      busy.current = false;
      if (mounted.current) setChecking(false);
    }
  }, []);
  useEffect(() => {
    mounted.current = true;
    refresh();
    const timer = setInterval(refresh, 30000);
    const nav = (event?: HashChangeEvent) => {
      if (window.location.hash === "#main") return;
      const route = getRoute();
      if (window.location.hash === "#race") {
        window.history.replaceState(null, "", "#drivers/race");
      }
      setRoute(route);
      if (event) requestAnimationFrame(() => {
        document.getElementById("main")?.focus({ preventScroll: true });
        window.scrollTo({ top: 0 });
      });
    };
    nav();
    window.addEventListener("hashchange", nav);
    return () => {
      mounted.current = false;
      clearInterval(timer);
      window.removeEventListener("hashchange", nav);
    };
  }, [refresh]);
  const [metric, setMetric] = useState<Metric>("portable");
  const reading = methods.some(n => n.id === view);
  const active = reading ? "methodology" : view;
  const race = discipline === "race";
  return (
    <div className="shell">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="site-header">
        <a href="#drivers/overall" className="site-brand" aria-label="F1 Analysis home">
          <i aria-hidden="true" className="stripes" /><strong>F1 Analysis</strong>
        </a>
        <nav className="site-navigation" aria-label="Main navigation">
          {navigation.map((n) => (
            <a
              href={n.id === "drivers" ? (race ? "#drivers/race" : "#drivers/overall")
                : n.id === "cars" && race ? "#cars/race" : `#${n.id}`}
              key={n.id}
              className={active === n.id ? "active" : ""}
              aria-current={active === n.id ? "page" : undefined}
            >
              <span>{n.name}</span>
            </a>
          ))}
        </nav>
        <div className="top-actions">
          <button
            className="icon-button"
            title="Check for new published results"
            aria-label="Check for updates"
            onClick={refresh}
            disabled={checking}
          >
            <RefreshCw size={17} className={checking ? "spin" : ""} />
          </button>
        </div>
      </header>
      <div className="workspace">
        <main id="main" tabIndex={-1}>
          {!data ? (
            <div className="loading panel">
              {error ? (
                <>
                  <TriangleAlert />
                  <h1>Waiting for a published dataset</h1>
                  <p>{error}</p>
                  <button onClick={refresh} className="button primary">
                    Try again
                  </button>
                </>
              ) : (
                <>
                  <LoaderCircle className="spin" />
                  <h1>Loading rankings</h1>
                </>
              )}
            </div>
          ) : (
            <>
              {(error || run?.state === "failed") && (
                <div className="notice warning" role="status">
                  <TriangleAlert size={18} />
                  <div>
                    <strong>
                      {error
                        ? "Update check unavailable"
                        : "The latest refresh failed"}
                    </strong>
                    <p>{error || "Showing the last published release."}</p>
                  </div>
                  <a href="#health">
                    View health <ArrowRight size={14} />
                  </a>
                </div>
              )}
              {run?.state === "running" && (
                <div className="notice" role="status">
                  <LoaderCircle size={17} className="spin" />
                  Refresh in progress: {run.stage}. Showing the last release.
                </div>
              )}
              {reading && <nav className="ranking-metrics methods-nav" aria-label="Methodology sections">
                {methods.map(item => <a key={item.id} href={`#${item.id}`}
                  aria-current={item.id === view ? "page" : undefined}>{item.name}</a>)}
              </nav>}
              {view === "drivers" && discipline === "overall" ? (
                <Simulation data={data} metric={metric} setMetric={setMetric} />
              ) : view === "drivers" || view === "cars" ? (
                <Rankings
                  key={view}
                  data={data}
                  car={view === "cars"}
                  discipline={discipline}
                  metric={metric}
                  setMetric={setMetric}
                />
              ) : view === "compare" ? (
                <Compare key={String(compareCars)} data={data} car={compareCars} metric={metric} setMetric={setMetric} />
              ) : view === "forecasts" ? (
                <Forecasts data={data} />
              ) : view === "methodology" ? (
                <MethodologyPage data={data} />
              ) : (
                <Health data={data} run={run} release={release} />
              )}
              <footer className="page-footer">
                <span>
                  Independent estimates. Not affiliated with Formula 1.
                </span>
                <span title={checked}>Checks for new releases every 30s</span>
              </footer>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
