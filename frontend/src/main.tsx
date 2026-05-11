import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import { Activity, Brain, Download, FileJson, FileUp, Image, Play, RefreshCw } from "lucide-react";
import "./styles.css";

type Mode = "preview" | "full";
type JobStatus = {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  message: string;
  error?: string | null;
  mode: Mode;
  total_patches?: number | null;
  completed_patches?: number;
  eta_seconds?: number | null;
};
type Artifact = {
  name: string;
  kind: "png" | "nifti" | "json" | "file";
  url: string;
  download_url: string;
  size: number;
};

const API_BASE = import.meta.env.VITE_API_BASE ?? "";

function apiUrl(path: string) {
  return `${API_BASE}${path}`;
}

function App() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<JobStatus | null>(null);
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [metrics, setMetrics] = useState<Record<string, unknown> | null>(null);
  const [apiHealth, setApiHealth] = useState<string>("Checking backend");

  useEffect(() => {
    fetch(apiUrl("/health"))
      .then((r) => r.json())
      .then((data) => setApiHealth(`${data.status} on ${data.device_name}`))
      .catch(() => setApiHealth("Backend offline"));
  }, []);

  useEffect(() => {
    if (!jobId) return;
    let stopped = false;
    async function poll() {
      try {
        const res = await fetch(apiUrl(`/jobs/${jobId}`));
        const data = (await res.json()) as JobStatus;
        if (stopped) return;
        setStatus(data);
        if (data.status === "completed") {
          const artifactRes = await fetch(apiUrl(`/jobs/${jobId}/artifacts`));
          const artifactData = await artifactRes.json();
          setArtifacts(artifactData.artifacts ?? []);
          const metricArtifact = (artifactData.artifacts ?? []).find((a: Artifact) => a.name === "metrics.json");
          if (metricArtifact) {
            const metricRes = await fetch(apiUrl(metricArtifact.download_url));
            setMetrics(await metricRes.json());
          } else {
            setMetrics(null);
          }
          return;
        }
        if (data.status !== "failed") {
          window.setTimeout(poll, 2500);
        }
      } catch {
        if (!stopped) window.setTimeout(poll, 4000);
      }
    }
    poll();
    return () => {
      stopped = true;
    };
  }, [jobId]);

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <Brain size={28} strokeWidth={1.8} />
          <div>
            <h1>Topo-Brain</h1>
            <p>3T to 7T diffusion inference</p>
          </div>
        </div>
        <div className="health">
          <Activity size={16} />
          <span>{apiHealth}</span>
        </div>
      </header>

      <section className="workspace">
        <UploadForm
          busy={status?.status === "queued" || status?.status === "running"}
          onCreated={(id) => {
            setJobId(id);
            setStatus(null);
            setArtifacts([]);
            setMetrics(null);
          }}
        />
        <div className="right-pane">
          <JobStatusPanel status={status} />
          <ResultsViewer artifacts={artifacts} metrics={metrics} jobId={jobId} />
        </div>
      </section>
    </main>
  );
}

function UploadForm({ busy, onCreated }: { busy: boolean; onCreated: (jobId: string) => void }) {
  const [input3t, setInput3t] = useState<File | null>(null);
  const [target7t, setTarget7t] = useState<File | null>(null);
  const [mask, setMask] = useState<File | null>(null);
  const [mode, setMode] = useState<Mode>("preview");
  const [overlap, setOverlap] = useState(32);
  const [seed, setSeed] = useState("");
  const [error, setError] = useState<string | null>(null);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setError(null);
    if (!input3t) {
      setError("Choose a normalized [-1, 1] 3T NIfTI file.");
      return;
    }
    const form = new FormData();
    form.append("input_3t", input3t);
    if (target7t) form.append("target_7t", target7t);
    if (mask) form.append("mask", mask);
    form.append("mode", mode);
    form.append("overlap", String(overlap));
    if (seed.trim()) form.append("seed", seed.trim());

    const res = await fetch(apiUrl("/jobs"), { method: "POST", body: form });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      setError(data.detail ?? "Failed to create job.");
      return;
    }
    const data = await res.json();
    onCreated(data.job_id);
  }

  return (
    <form className="panel upload-panel" onSubmit={submit}>
      <div className="panel-title">
        <FileUp size={20} />
        <h2>Upload</h2>
      </div>

      <FileField label="Input 3T NIfTI" required file={input3t} onChange={setInput3t} />
      <FileField label="Target 7T NIfTI" file={target7t} onChange={setTarget7t} />
      <FileField label="Brain mask" file={mask} onChange={setMask} />

      <div className="field">
        <span className="label">Mode</span>
        <div className="segments">
          <button type="button" className={mode === "preview" ? "active" : ""} onClick={() => setMode("preview")}>
            Preview
          </button>
          <button type="button" className={mode === "full" ? "active" : ""} onClick={() => setMode("full")}>
            Full Volume
          </button>
        </div>
      </div>

      {mode === "full" && (
        <label className="field">
          <span className="label">Overlap</span>
          <input type="number" min={0} max={63} value={overlap} onChange={(e) => setOverlap(Number(e.target.value))} />
        </label>
      )}

      <label className="field">
        <span className="label">Seed</span>
        <input value={seed} onChange={(e) => setSeed(e.target.value)} placeholder="Optional" />
      </label>

      {error && <div className="error-box">{error}</div>}

      <button className="run-button" disabled={busy} type="submit">
        {busy ? <RefreshCw className="spin" size={18} /> : <Play size={18} />}
        Run inference
      </button>
    </form>
  );
}

function FileField({
  label,
  required,
  file,
  onChange
}: {
  label: string;
  required?: boolean;
  file: File | null;
  onChange: (file: File | null) => void;
}) {
  return (
    <label className="field file-field">
      <span className="label">
        {label}
        {required ? " *" : ""}
      </span>
      <input
        type="file"
        accept=".nii,.gz,.nii.gz"
        onChange={(event) => onChange(event.target.files?.[0] ?? null)}
      />
      <span className="filename">{file?.name ?? "No file selected"}</span>
    </label>
  );
}

function JobStatusPanel({ status }: { status: JobStatus | null }) {
  const pct = Math.round((status?.progress ?? 0) * 100);
  return (
    <section className="panel status-panel">
      <div className="panel-title">
        <Activity size={20} />
        <h2>Job Status</h2>
      </div>
      {!status ? (
        <p className="muted">No active job.</p>
      ) : (
        <>
          <div className="status-row">
            <strong>{status.status}</strong>
            <span>{pct}%</span>
          </div>
          <div className="progress-track">
            <div style={{ width: `${pct}%` }} />
          </div>
          <p className="message">{status.error ?? status.message}</p>
          {status.total_patches ? (
            <div className="job-grid">
              <span>Patches</span>
              <strong>
                {status.completed_patches}/{status.total_patches}
              </strong>
              <span>ETA</span>
              <strong>{formatEta(status.eta_seconds)}</strong>
            </div>
          ) : null}
        </>
      )}
    </section>
  );
}

function ResultsViewer({
  artifacts,
  metrics,
  jobId
}: {
  artifacts: Artifact[];
  metrics: Record<string, unknown> | null;
  jobId: string | null;
}) {
  const pngs = artifacts.filter((a) => a.kind === "png");
  const downloads = artifacts.filter((a) => a.kind !== "png");
  const metricRows = useMemo(() => {
    if (!metrics) return [];
    return ["ssim", "psnr", "dice", "hd95_mm"]
      .filter((key) => typeof metrics[key] === "number")
      .map((key) => [key, metrics[key] as number] as const);
  }, [metrics]);

  return (
    <section className="panel results-panel">
      <div className="panel-title">
        <Image size={20} />
        <h2>Results</h2>
      </div>
      {!jobId ? <p className="muted">Completed outputs will appear here.</p> : null}

      {metricRows.length > 0 && (
        <div className="metrics">
          {metricRows.map(([key, value]) => (
            <div key={key}>
              <span>{key.replace("_", " ")}</span>
              <strong>{Number.isFinite(value) ? value.toFixed(key === "psnr" || key === "hd95_mm" ? 2 : 4) : "N/A"}</strong>
            </div>
          ))}
        </div>
      )}

      {pngs.length > 0 && (
        <div className="image-grid">
          {pngs.map((artifact) => (
            <figure key={artifact.name}>
              <img src={apiUrl(artifact.url)} alt={artifact.name} />
              <figcaption>{artifact.name}</figcaption>
            </figure>
          ))}
        </div>
      )}

      {artifacts.length > 0 && (
        <div className="downloads">
          {downloads.map((artifact) => (
            <a key={artifact.name} href={apiUrl(artifact.download_url)}>
              {artifact.kind === "json" ? <FileJson size={16} /> : <Download size={16} />}
              {artifact.name}
            </a>
          ))}
          {jobId && (
            <a href={apiUrl(`/jobs/${jobId}/download/artifacts.zip`)}>
              <Download size={16} />
              artifacts.zip
            </a>
          )}
        </div>
      )}
    </section>
  );
}

function formatEta(seconds?: number | null) {
  if (seconds == null || !Number.isFinite(seconds)) return "Calculating";
  if (seconds < 60) return `${Math.max(0, Math.round(seconds))}s`;
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return `${mins}m ${secs}s`;
}

createRoot(document.getElementById("root")!).render(<App />);
