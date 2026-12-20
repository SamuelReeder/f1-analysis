import { useState, useRef, useEffect, useCallback } from "react";
import {
  ArrowLeft,
  ArrowRight,
  LoaderCircle,
  RefreshCw,
  TriangleAlert,
} from "lucide-react";
import type {
  Dataset,
  Discipline,
  Metric,
  OverallPreview,
  Release,
  RunStatus,
  View,
} from "./types";
import Rankings from "./views/Rankings";
import Briefing, { BRIEFING_CHAPTERS } from "./views/Briefing";
import Overall from "./views/Overall";
import Compare from "./views/Compare";
import Health from "./views/Health";
import Forecasts from "./views/Forecasts";
import MethodologyPage from "./views/MethodologyPage";

const navigation = [
  { id: "briefing", name: "Briefing" },
  { id: "drivers", name: "Drivers" },
  { id: "cars", name: "Cars" },
  { id: "compare", name: "Head to head" },
  { id: "forecasts", name: "Track record" },
  { id: "methodology", name: "Methodology" },
  { id: "health", name: "Model health" },
] as const;
function getRoute(): { view: View; discipline: Discipline; chapter: string } {
  const [page, metric] = window.location.hash.slice(1).split("/");
  if (page === "race") return { view: "drivers", discipline: "race", chapter: "qualifying" };
  const view = navigation.some((n) => n.id === page)
    ? (page as View)
    : "briefing";
  return {
    view,
    chapter: BRIEFING_CHAPTERS.some((c) => c.id === metric) ? metric : "qualifying",
    discipline:
      (view === "drivers" || view === "cars") && metric === "race"
        ? "race"
        : view === "drivers" && metric === "overall"
          ? "overall"
          : "qualifying",
  };
}

export default function App() {
  const [{ view, discipline, chapter }, setRoute] = useState(getRoute);
  const [data, setData] = useState<Dataset>();
  const [preview, setPreview] = useState<OverallPreview>();
  const [release, setRelease] = useState<Release>();
  const releaseRef = useRef("");
  const eventRef = useRef("");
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
      // Optional: an absent or malformed preview leaves the Overall view withheld.
      const candidate: OverallPreview | undefined = await get("overall_preview.json").catch(() => undefined);
      const nextPreview = candidate?.schema_version === 1 && candidate.validated === false &&
        Array.isArray(candidate.standings) && candidate.standings.length > 0 &&
        candidate.combined_validation?.gate === false &&
        Array.isArray(candidate.components) && candidate.race_pace_diagnostics?.converged === true &&
        Array.isArray(candidate.combined_validation.seasons) &&
        [candidate.combined_validation.mean_diff_per_race, candidate.combined_validation.ci95?.[0],
          candidate.combined_validation.ci95?.[1], candidate.race_pace_diagnostics.rhat_max,
          candidate.race_pace_diagnostics.n_draws, candidate.simulated_seasons].every(Number.isFinite) &&
        candidate.standings.every(row => row?.driver_id && row.name &&
          Number.isFinite(row.points_per_race) && Number.isFinite(row.p_title) &&
          row.p_title >= 0 && row.p_title <= 1 && row.rank_lo >= 1 && row.rank_hi >= row.rank_lo)
        ? candidate : undefined;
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
          eventRef.current = next.meta.data_as_of.event_id;
        }
      }
      // Only pair a preview with the release it describes, after validating the release.
      if (mounted.current) {
        setPreview(nextPreview?.data_as_of?.event_id === eventRef.current ? nextPreview : undefined);
        setRelease(pointer);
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
  const [metric, setMetric] = useState<Metric>("headline");
  const returnChapter = view === "drivers" && discipline === "overall" ? "overall"
    : (view === "drivers" || view === "cars") && discipline === "race" ? "race"
    : view === "cars" || (view === "compare" && chapter === "cars") ? "cars"
    : view === "forecasts" || view === "health" || view === "methodology" ? "evidence" : "qualifying";
  return (
    <div className="shell">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="site-header">
        <a href="#briefing" className="site-brand" aria-label="F1 Analysis — briefing">
          <i aria-hidden="true" className="stripes" /><strong>F1 Analysis</strong>
        </a>
        <nav className="site-navigation" aria-label="Main navigation">
          {navigation.map((n) => (
            <a
              href={`#${n.id}${n.id === "drivers" && discipline === "overall" ? "/overall" : (n.id === "drivers" || n.id === "cars") && discipline === "race" ? "/race" : ""}`}
              key={n.id}
              className={view === n.id ? "active" : ""}
              aria-current={view === n.id ? "page" : undefined}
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
              {view !== "briefing" && (
                <div className="explore-context">
                  <a href={`#briefing/${returnChapter}`}><ArrowLeft size={15} aria-hidden="true" />Back to briefing</a>
                </div>
              )}
              {view === "briefing" ? (
                <Briefing data={data} chapter={chapter} preview={preview} />
              ) : view === "drivers" && discipline === "overall" ? (
                <Overall result={data.overall} preview={preview} dataAsOf={data.meta.data_as_of} />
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
                <Compare key={chapter} data={data} car={chapter === "cars"} metric={metric} setMetric={setMetric} />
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
                <span title={checked}>Update check every 30s</span>
              </footer>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
