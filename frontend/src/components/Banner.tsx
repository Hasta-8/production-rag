import type { Preset, Ready } from "../api";
import type { RunState } from "../run";

export type View = "single" | "compare";

export function Banner({
  ready,
  readyError,
  run,
  view,
  onView,
  hosted = false,
  replayMode,
  onReplayMode,
}: {
  hosted?: boolean; // the static GitHub Pages demo: recorded runs only
  ready: Ready | null;
  readyError: string | null;
  run: RunState;
  view: View;
  onView: (v: View) => void;
  replayMode: boolean;
  onReplayMode: (on: boolean) => void;
}) {
  let queue = "idle";
  if (run.status === "running")
    queue = run.queuedPosition ? `busy · you're next (#${run.queuedPosition})` : "answering";
  if (run.error?.code === "busy") queue = "busy · another question is being answered";
  return (
    <header className="banner">
      <div className="brand">Production RAG</div>
      <div className="facts" data-testid="banner">
        {hosted ? (
          <>
            <strong className="demo">RECORDED DEMO</strong>
            <span>real runs, recorded on a laptop CPU{ready ? ` · ${ready.models.primary}` : ""}</span>
            {ready && <span>{ready.documents} papers indexed</span>}
            <span>no new questions here</span>
          </>
        ) : ready ? (
          <>
            {ready.demo_mode && <strong className="demo">DEMO MODE</strong>}
            <span>local models · {ready.models.primary}</span>
            <span>{ready.documents} papers</span>
            <span>one question at a time</span>
            {ready.demo_mode && <span>uploads off</span>}
            <span className={`queue ${queue.startsWith("busy") ? "warn" : ""}`}>queue: {queue}</span>
          </>
        ) : (
          <span className="warn">
            {readyError ?? "connecting…"}
            {readyError ? " · Replay mode still works" : ""}
          </span>
        )}
      </div>
      {!hosted && (
        <button
          type="button"
          className={`replay-toggle ${replayMode ? "on" : ""}`}
          aria-pressed={replayMode}
          onClick={() => onReplayMode(!replayMode)}
          title="Play recorded runs of the presets instead of running the model"
        >
          Replay mode {replayMode ? "on" : "off"}
        </button>
      )}
      <div className="views" role="tablist" aria-label="View">
        {(["single", "compare"] as const).map((v) => (
          <button
            key={v}
            role="tab"
            aria-selected={view === v}
            className={view === v ? "active" : ""}
            onClick={() => onView(v)}
          >
            {v === "single" ? "Single" : "Compare"}
          </button>
        ))}
      </div>
    </header>
  );
}

export function PresetBar({
  presets,
  onPick,
  disabled,
}: {
  presets: Preset[];
  onPick: (p: Preset) => void;
  disabled: boolean;
}) {
  if (!presets.length) return null;
  return (
    <nav className="presets" aria-label="Preset questions">
      {presets.map((p) => (
        <button key={p.id} type="button" title={p.shows} disabled={disabled} onClick={() => onPick(p)}>
          {p.label}
        </button>
      ))}
    </nav>
  );
}
