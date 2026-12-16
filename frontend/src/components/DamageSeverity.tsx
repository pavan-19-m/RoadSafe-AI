import React, { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { apiRequest } from "../lib/api";
import { useAuth } from "../lib/auth";
import { ErrorAlert } from "./UiPrimitives";


const uploadClass = "block min-w-0 cursor-pointer rounded-lg border border-dashed border-[#253A4D] bg-[#101820] p-3 hover:border-[#E04F45] focus-within:border-[#E04F45]";
const numberClass = "mt-1 block w-full rounded border border-[#253A4D] bg-[#101820] p-2";

interface DamageVersion {
  id: string;
  version: number;
  status: string;
  metrics: { macro_f1?: number; accuracy?: number; scope?: string };
}

interface DamageItem {
  filename: string;
  analysis_id?: string;
  status: string;
  warning?: string;
  scene?: string;
  scene_confidence?: number;
  scene_warning?: string;
  detector_warning?: string;
  model_name?: string;
  target_class_explained?: string;
  confidence?: number;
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
  const [includeScene, setIncludeScene] = useState(true);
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
      <form className="grid items-end gap-3 sm:grid-cols-[1fr_auto]" onSubmit={(event) => {
        event.preventDefault();
        if (archives.length) void perform(async () => {
          const body = new FormData();
          archives.forEach((archive) => body.append("files", archive));
          setUpload(await apiRequest("/images/severity/upload", { method: "POST", body }));
        });
      }}>
        <label className={uploadClass}>
          <span className="block font-medium">Choose labelled ZIP files</span>
          <span className="block break-all text-xs text-[#A7B1BA]">{archives.length ? archives.map((file) => file.name).join(", ") : "ZIP with Minor, Moderate, and Severe folders"}</span>
          <input className="sr-only" type="file" accept=".zip" multiple disabled={busy}
            onChange={(e) => { setArchives(Array.from(e.target.files || [])); setUpload(undefined); setError(""); }} />
        </label>
        <button className="rs-btn-primary px-3 py-1" disabled={!archives.length || busy}>Validate ZIP</button>
      </form>
      {upload && <p>Validated · {Object.entries(upload.counts).map(([split, counts]) =>
        `${split} (${Object.entries(counts).map(([label, count]) => `${label} ${count}`).join(", ")})`).join(" · ")}</p>}
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
      <label>Epochs <input className={numberClass} type="number" min={1} max={30} value={epochs}
        placeholder="Default" onChange={(e) => setEpochs(e.target.value)} /></label>
        <label>Batch size <input className={numberClass} type="number" min={1} max={32} value={batchSize} onChange={(e) => setBatchSize(e.target.value)} /></label>
        <label>Learning rate <input className={numberClass} type="number" min={0.000001} max={0.01} step="any" value={rate} onChange={(e) => setRate(e.target.value)} /></label>
        <label>Patience <input className={numberClass} type="number" min={1} max={15} value={patience} onChange={(e) => setPatience(e.target.value)} /></label>
        <label className="sm:col-span-2"><input type="checkbox" checked={fineTune} onChange={(e) => setFineTune(e.target.checked)} /> Fine-tune final backbone block</label>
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
    {user?.role !== "VIEWER" && <form className="grid items-end gap-3 sm:grid-cols-[1fr_auto]" onSubmit={(event) => {
      event.preventDefault();
      void perform(async () => {
        const body = new FormData();
        files.forEach((file) => body.append("files", file));
        setResult(await apiRequest(`/images/severity/predict?include_artifacts=false&include_scene=${includeScene}`, { method: "POST", body }));
      });
    }}>
      <label className={uploadClass}>
        <span className="block font-medium">Choose unseen images (5–100)</span>
        <span className="block break-all text-xs text-[#A7B1BA]">{files.length ? `${files.length} selected · ${files.map((file) => file.name).join(", ")}` : "JPEG, PNG, or WebP · up to 8 MiB per image"}</span>
        <input className="sr-only" type="file" disabled={!active || busy} multiple accept=".jpeg,.jpg,.png,.webp"
          onChange={(e) => { setFiles(Array.from(e.target.files || [])); setError(""); }} />
      </label>
      <label className="flex items-center gap-2 text-xs sm:col-span-2">
        <input type="checkbox" checked={includeScene} disabled={busy}
          onChange={(event) => setIncludeScene(event.target.checked)} />
        Include accident scene classification and object detection (slower)
      </label>
      {(files.length > 100 || (files.length > 0 && files.length < 5)) && <p role="alert" className="text-sm text-[#E04F45]">Select between 5 and 100 images.</p>}
      <button className="rs-btn-primary px-3 py-1" disabled={!active || busy || files.length < 5 || files.length > 100}>Estimate Damage</button>
    </form>}
    {result && <div className="space-y-3">
      <p>{result.estimated} estimates from {result.total} images</p>
      {result.items.map((item, index) => <details key={index} open={index === 0}>
        <summary>{item.filename} · {item.predicted_class || item.status} · {item.model_name || "Vehicle Damage Severity"} v{item.model_version}</summary>
        <p>Status: {item.status}{item.confidence != null && ` · Confidence ${(item.confidence * 100).toFixed(1)}%`}</p>
        {item.target_class_explained && <p>Vehicle damage Grad-CAM target: {item.target_class_explained}</p>}
        {item.scene && item.scene !== "skipped" && <p>Accident Scene CNN: {item.scene}{item.scene_confidence != null && ` · ${(item.scene_confidence * 100).toFixed(1)}%`}</p>}
        {item.scene_warning && <p>{item.scene_warning}</p>}
        {item.detector_warning && <p>{item.detector_warning}</p>}
        {item.objects?.detections?.length ? <p>Objects: {item.objects.detections.map(({ label }) => label).join(", ")}</p> : null}
        {item.warning && <p>{item.warning}</p>}
        {item.probabilities && <p>{Object.entries(item.probabilities).map(([label, value]) => `${label} ${(value * 100).toFixed(1)}%`).join(" · ")}</p>}
        {item.analysis_id && <div className="grid gap-3 md:grid-cols-3">
          {(["original", "heatmap", "overlay"] as const).map((kind) => (
            <figure key={kind}>
              <figcaption className="text-sm capitalize">{kind}</figcaption>
              <img loading="lazy" className="h-48 w-full rounded bg-[#101820] object-contain"
                alt={`Vehicle damage ${kind}`}
                src={`/api/v1/images/analyses/${item.analysis_id}/gradcam?kind=${kind}`} />
            </figure>
          ))}
        </div>}
        {item.explanation && <p>{item.explanation}</p>}
      </details>)}
    </div>}
  </section>;
}
