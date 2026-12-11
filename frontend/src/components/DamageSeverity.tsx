import React, { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { apiRequest } from "../lib/api";
import { useAuth } from "../lib/auth";
import { ErrorAlert } from "./UiPrimitives";

interface DamageVersion {
  id: string;
  version: number;
  status: string;
  metrics: { macro_f1?: number; accuracy?: number; scope?: string };
}

interface DamageItem {
  filename: string;
  status: string;
  warning?: string;
  scene?: string;
  predicted_class?: string;
  probabilities?: Record<string, number>;
  overlay_png_base64?: string;
  original_png_base64?: string;
  heatmap_png_base64?: string;
  explanation?: string;
  model_version: number;
  objects?: { detections?: Array<{ label: string }> };
}

export function DamageSeverity() {
  const { user } = useAuth();
  const client = useQueryClient();
  const [archives, setArchives] = useState<File[]>([]);
  const [batchSize, setBatchSize] = useState("16");
  const [rate, setRate] = useState("0.0001");
  const [patience, setPatience] = useState("5");
  const [fineTune, setFineTune] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const [upload, setUpload] = useState<{ job_id: string; counts: Record<string, Record<string, number>> }>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [epochs, setEpochs] = useState("");
  const [result, setResult] = useState<{ total: number; estimated: number; items: DamageItem[] }>();

  const { data: versions } = useQuery({
    queryKey: ["damage-models"],
    queryFn: () => apiRequest<DamageVersion[]>("/images/severity/models"),
    refetchInterval: 5000,
  });
  const { data: jobs } = useQuery({
    queryKey: ["damage-jobs"],
    queryFn: () => apiRequest<Array<{ id: string; model_type: string; status: string; progress: number; error_message?: string }>>("/training"),
    enabled: user?.role === "ADMIN",
    refetchInterval: 3000,
  });
  const active = versions?.find((item) => item.status === "ACTIVE");

  async function perform(work: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await work();
      await client.invalidateQueries({ queryKey: ["damage-models"] });
      await client.invalidateQueries({ queryKey: ["damage-jobs"] });
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Request failed");
    } finally {
      setBusy(false);
    }
  }

  return <section className="rs-card space-y-4 p-4">
    <h2 className="text-lg font-semibold">Vehicle Damage Severity</h2>
    <p className="text-sm">Classifies visible damage as Minor, Moderate or Severe across vehicle types. A photograph cannot establish injury severity.</p>
    <p role="status">{active ? `Active model v${active.version}` : versions?.length ? "Select an evaluated version to activate it." : "Severity model not trained"}</p>
    {error && <ErrorAlert message={error} />}
    {user?.role === "ADMIN" && <div className="space-y-3">
      <form className="flex flex-wrap items-center gap-2" onSubmit={(event) => {
        event.preventDefault();
        if (archives.length) void perform(async () => {
          const body = new FormData();
          archives.forEach((archive) => body.append("files", archive));
          setUpload(await apiRequest("/images/severity/upload", { method: "POST", body }));
        });
      }}>
        <label>Labelled ZIP <input type="file" accept=".zip" multiple onChange={(e) => setArchives(Array.from(e.target.files || []))} /></label>
        <button className="rs-btn-primary px-3 py-1" disabled={!archives.length || busy}>Validate ZIP</button>
      </form>
      {upload && <p>Validated · {Object.entries(upload.counts).map(([split, counts]) =>
        `${split} (${Object.entries(counts).map(([label, count]) => `${label} ${count}`).join(", ")})`).join(" · ")}</p>}
      <label>Epochs <input className="w-16 bg-slate-950" type="number" min={1} max={30} value={epochs}
        placeholder="Default" onChange={(e) => setEpochs(e.target.value)} /></label>
      <div className="flex flex-wrap gap-3">
        <label>Batch size <input className="w-16 bg-slate-950" type="number" min={1} max={32} value={batchSize} onChange={(e) => setBatchSize(e.target.value)} /></label>
        <label>Learning rate <input className="w-24 bg-slate-950" type="number" min={0.000001} max={0.01} step="any" value={rate} onChange={(e) => setRate(e.target.value)} /></label>
        <label>Patience <input className="w-16 bg-slate-950" type="number" min={1} max={15} value={patience} onChange={(e) => setPatience(e.target.value)} /></label>
        <label><input type="checkbox" checked={fineTune} onChange={(e) => setFineTune(e.target.checked)} /> Fine-tune final backbone block</label>
      </div>
      {jobs?.filter((job) => job.model_type === "vehicle_damage_resnet18").map((job) => <div key={job.id} className="flex flex-wrap gap-2">
        <span>{job.id.slice(0, 8)} · {job.status} · {Math.round(job.progress * 100)}%</span>
        {job.error_message && <span>{job.error_message}</span>}
        {["DRAFT", "FAILED", "CANCELLED"].includes(job.status) && <button className="rs-btn-primary px-2"
          disabled={busy} onClick={() => void perform(async () => {
            const params = new URLSearchParams({ batch_size: batchSize, learning_rate: rate, patience, fine_tune: String(fineTune) });
            if (epochs) params.set("epochs", epochs);
            await apiRequest(`/images/severity/train/${job.id}?${params}`, { method: "POST" });
          })}>Train Severity Model</button>}
      </div>)}
      {versions?.map((version) => <div key={version.id} className="flex flex-wrap gap-2">
        <span>v{version.version} · {version.status} · Validation macro F1 {version.metrics.macro_f1 ?? "Unavailable"}</span>
        {version.status !== "ACTIVE" && <button className="rs-btn-primary px-2" disabled={busy}
          onClick={() => void perform(async () => {
            await apiRequest(`/models/${version.id}/status?status_value=ACTIVE`, { method: "PATCH" });
          })}>Activate</button>}
      </div>)}
    </div>}
    {user?.role !== "VIEWER" && <form className="flex flex-wrap gap-2" onSubmit={(event) => {
      event.preventDefault();
      void perform(async () => {
        const body = new FormData();
        files.forEach((file) => body.append("files", file));
        setResult(await apiRequest("/images/severity/predict", { method: "POST", body }));
      });
    }}>
      <label>Unseen images (1–10) <input type="file" disabled={!active} multiple accept=".jpeg,.jpg,.png,.webp"
        onChange={(e) => setFiles(Array.from(e.target.files || []))} /></label>
      <button className="rs-btn-primary px-3 py-1" disabled={!active || busy || !files.length || files.length > 10}>Estimate Damage</button>
    </form>}
    {result && <div className="space-y-3">
      <p>{result.estimated} estimates from {result.total} images</p>
      {result.items.map((item, index) => <details key={index}>
        <summary>{item.filename} · {item.predicted_class || item.status} · v{item.model_version}</summary>
        {item.scene && <p>Scene classifier: {item.scene}</p>}
        {item.objects?.detections?.length ? <p>Objects: {item.objects.detections.map(({ label }) => label).join(", ")}</p> : null}
        {item.warning && <p>{item.warning}</p>}
        {item.probabilities && <p>{Object.entries(item.probabilities).map(([label, value]) => `${label} ${(value * 100).toFixed(1)}%`).join(" · ")}</p>}
        {item.original_png_base64 && <img className="max-h-80" alt="Submitted image" src={`data:image/png;base64,${item.original_png_base64}`} />}
        {item.heatmap_png_base64 && <img className="max-h-80" alt="Vehicle damage Grad-CAM heatmap" src={`data:image/png;base64,${item.heatmap_png_base64}`} />}
        {item.overlay_png_base64 && <img className="max-h-80" alt="Vehicle damage Grad-CAM overlay" src={`data:image/png;base64,${item.overlay_png_base64}`} />}
        {item.explanation && <p>{item.explanation}</p>}
      </details>)}
    </div>}
  </section>;
}
