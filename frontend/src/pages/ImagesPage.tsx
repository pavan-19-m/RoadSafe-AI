import React, { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Camera, Download, FlaskConical, Info, Layers, Search } from "lucide-react";
import { apiRequest, ApiError } from "../lib/api";
import { useAuth } from "../lib/auth";
import { DamageSeverity } from "../components/DamageSeverity";
import { ErrorAlert, PageHeader, StatCard, StatusBadge } from "../components/UiPrimitives";

interface ImageSample {
  sample_id: number;
  filename: string;
  true_label: string;
}

interface StructuredReport {
  A_incident_image_overview: Record<string, unknown>;
  B_what_is_visibly_happening: Record<string, { text: string; tag: string }>;
  C_vehicle_damage: { affected_vehicle: string; visible_damaged_area: string; damage_category: string; tag: string };
  D_safety_indicators: { helmet_visibility_and_detection: string; seatbelt_visibility_and_detection: string; visible_safety_evidence: string };
  E_possible_contributing_factors: Array<{ category: string; statement: string; tag: string }>;
  F_unknown_or_unverifiable_information: Record<string, string>;
  object_detections: Array<{ label: string; confidence: number; bbox: number[] }>;
}

interface ImageAnalysisRes {
  id: string;
  original_filename: string;
  task_type: string;
  model_version?: number;
  model_name?: string;
  predicted_class: string;
  target_class_explained: string;
  confidence: number;
  probabilities: Record<string, number>;
  target_layer: string;
  object_detections?: { image_sha256?: string; gradcam_constant?: boolean; counts?: Record<string, number>; detections?: Array<{ label: string; confidence: number }> };
  ground_truth_label?: string | null;
  is_correct?: boolean | null;
  structured_report?: StructuredReport;
}

interface BatchExperiment {
  id: string;
  name: string;
  dataset_source: string;
  model_version: number;
  total_selected: number;
  total_processed: number;
  failed_count: number;
  metrics: { has_ground_truth?: boolean; task_type?: string; accuracy?: number; macro_f1?: number; confusion_matrix?: number[][] };
  items: Array<{
    analysis_id: string;
    filename: string;
    ground_truth: string | null;
    predicted_class: string;
    confidence: number;
    is_correct: boolean | null;
    vehicles_detected?: number;
    people_detected?: number;
  }>;
}

interface VisionTaskInfo {
  task_type: string;
  name: string;
  purpose: string;
  dataset_source?: string;
  labels?: string[];
  version?: number | null;
  metrics?: { accuracy?: number; macro_f1?: number; split_counts?: Record<string, number> } | null;
  limitations: string;
}

export function ImagesPage() {
  const { user } = useAuth();
  const qc = useQueryClient();
  const [tab, setTab] = useState<"single" | "batch" | "models">("single");
  const [taskType, setTaskType] = useState<"accident_scene" | "road_surface">("accident_scene");
  const [singleTask, setSingleTask] = useState<"accident_scene" | "road_surface" | "vehicle_damage">("accident_scene");
  const [selectedSample, setSelectedSample] = useState<string>("");
  const [file, setFile] = useState<File | null>(null);
  const [batchFiles, setBatchFiles] = useState<FileList | null>(null);
  const [targetClass, setTargetClass] = useState<string>("");
  const [result, setResult] = useState<ImageAnalysisRes | null>(null);
  const [activeExp, setActiveExp] = useState<BatchExperiment | null>(null);
  const [filterCls, setFilterCls] = useState<string>("ALL");
  const [searchQ, setSearchQ] = useState<string>("");
  const [err, setErr] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  const { data: samplesData } = useQuery({
    queryKey: ["image-samples", singleTask],
    enabled: singleTask !== "vehicle_damage",
    queryFn: () => apiRequest<{ samples: ImageSample[] }>(`/images/samples?task_type=${singleTask}`),
  });

  const { data: experiments } = useQuery({
    queryKey: ["image-experiments"],
    queryFn: () => apiRequest<BatchExperiment[]>("/images/experiments"),
  });

  const { data: modelsInfo } = useQuery({
    queryKey: ["vision-models-info"],
    queryFn: () => apiRequest<{ tasks: VisionTaskInfo[] }>("/images/models-info"),
  });

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    setRunning(true);
    try {
      const qs = new URLSearchParams({ task_type: singleTask });
      if (!file && selectedSample !== "") qs.set("sample_id", selectedSample);
      if (targetClass !== "") qs.set("target_class", targetClass);
      const fd = new FormData();
      if (file) fd.append("file", file);
      const res = await apiRequest<ImageAnalysisRes>(`/images/analyze?${qs.toString()}`, {
        method: "POST",
        body: file ? fd : undefined,
      });
      setResult(res);
      await qc.invalidateQueries({ queryKey: ["gallery-analyses"] });
    } catch (error) {
      setErr(error instanceof ApiError ? error.message : "Image analysis failed");
    } finally {
      setRunning(false);
    }
  };

  const handleRunHeldOutBatch = async () => {
    setErr(null);
    setRunning(true);
    try {
      const exp = await apiRequest<BatchExperiment>(
        `/images/batch-analyze?use_heldout_test=true&task_type=${taskType}&name=${encodeURIComponent(
          taskType === "accident_scene"
            ? "Held-Out 24-Image Accident Scene Experiment"
            : "Held-Out 23-Image Road Surface Experiment"
        )}`,
        { method: "POST" }
      );
      setActiveExp(exp);
      await qc.invalidateQueries({ queryKey: ["image-experiments"] });
      await qc.invalidateQueries({ queryKey: ["gallery-analyses"] });
    } catch (error) {
      setErr(error instanceof ApiError ? error.message : "Batch experiment failed");
    } finally {
      setRunning(false);
    }
  };

  const handleBatchUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!batchFiles || batchFiles.length === 0) return;
    setErr(null);
    setRunning(true);
    try {
      const fd = new FormData();
      Array.from(batchFiles).forEach((f) => fd.append("files", f));
      const exp = await apiRequest<BatchExperiment>(
        `/images/batch-analyze?task_type=${taskType}&name=Custom%20Batch%20Analysis`,
        { method: "POST", body: fd }
      );
      setActiveExp(exp);
      await qc.invalidateQueries({ queryKey: ["image-experiments"] });
    } catch (error) {
      setErr(error instanceof ApiError ? error.message : "Batch upload failed");
    } finally {
      setRunning(false);
    }
  };

  const openExperimentItem = async (analysisId: string) => {
    const detail = await apiRequest<ImageAnalysisRes>(`/images/analyses/${analysisId}`);
    setResult(detail);
    setTab("single");
  };

  const shownExp = activeExp || experiments?.[0] || null;
  const filteredItems = (shownExp?.items || []).filter((it) => {
    const matchCls = filterCls === "ALL" || it.predicted_class.toUpperCase() === filterCls;
    const matchQ = !searchQ || it.filename.toLowerCase().includes(searchQ.toLowerCase());
    return matchCls && matchQ;
  });

  return (
    <div className="space-y-6">
      <PageHeader
        title="Accident Image Analysis, Object Detection &amp; Grad-CAM"
        subtitle="Separated vision pipelines: Accident Scene CNN (ResNet18), COCO Vehicle/Person Detector, and Road Surface CNN (Plain vs Pothole)."
        actions={
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => setTab("single")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium ${
                tab === "single" ? "bg-[#E04F45] text-white" : "border border-[#253A4D] text-[#A7B1BA]"
              }`}
            >
              <Camera className="h-3.5 w-3.5" /> Single Image &amp; Report
            </button>
            <button
              type="button"
              onClick={() => setTab("batch")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium ${
                tab === "batch" ? "bg-[#E04F45] text-white" : "border border-[#253A4D] text-[#A7B1BA]"
              }`}
            >
              <Layers className="h-3.5 w-3.5" /> 20+ Image Experiment
            </button>
            <button
              type="button"
              onClick={() => setTab("models")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium ${
                tab === "models" ? "bg-[#E04F45] text-white" : "border border-[#253A4D] text-[#A7B1BA]"
              }`}
            >
              <Info className="h-3.5 w-3.5" /> Vision Model Registry
            </button>
          </div>
        }
      />
      <DamageSeverity />

      {err && <ErrorAlert message={err} />}

      {tab === "models" && (
        <div className="grid gap-4 md:grid-cols-2">
          {(modelsInfo?.tasks || []).map((t) => (
            <div key={t.task_type} className="rs-card p-4 text-xs space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-[#F2F4F5]">{t.name}</span>
                {t.version != null && <StatusBadge status={`v${t.version}`} />}
              </div>
              <p className="text-[#A7B1BA]">{t.purpose}</p>
              {t.dataset_source && <div className="text-[#A7B1BA]">Dataset: <span className="text-[#F2F4F5]">{t.dataset_source}</span></div>}
              {t.labels && <div className="text-[#A7B1BA]">Labels: <span className="font-mono text-[#F2F4F5]">{t.labels.join(", ")}</span></div>}
              {t.metrics && (
                <div className="rounded bg-[#101820] p-2 font-mono text-[11px] text-[#F2F4F5]">
                  Test Acc: {((t.metrics.accuracy ?? 0) * 100).toFixed(2)}% | Macro-F1: {(t.metrics.macro_f1 ?? 0).toFixed(4)}
                  {t.metrics.split_counts && ` | Split: ${t.metrics.split_counts.train}/${t.metrics.split_counts.val}/${t.metrics.split_counts.test}`}
                </div>
              )}
              <div className="text-[11px] text-amber-300/90">Limitations: {t.limitations}</div>
            </div>
          ))}
        </div>
      )}

      {tab === "single" && (
        <>
          {(user?.role === "ADMIN" || user?.role === "ANALYST") && (
            <form onSubmit={handleAnalyze} className="rs-card grid items-end gap-3 p-4 sm:grid-cols-2 xl:grid-cols-3">
              <select
                aria-label="Analysis task"
                value={singleTask}
                onChange={(e) => {
                  setSingleTask(e.target.value as typeof singleTask);
                  setSelectedSample("");
                  setTargetClass("");
                }}
                className="rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-1.5 text-xs text-[#F2F4F5]"
              >
                <option value="accident_scene">Task: Accident Scene (ResNet18 + COCO)</option>
                <option value="road_surface">Task: Road Surface (Plain vs Pothole)</option>
                <option value="vehicle_damage">Task: Vehicle Damage Severity (ResNet18)</option>
              </select>
              <label className="block min-w-0 cursor-pointer rounded-lg border border-dashed border-[#253A4D] bg-[#101820] p-3 hover:border-[#E04F45] focus-within:border-[#E04F45]">
                <span className="block text-xs font-medium">Choose image</span>
                <span className="block break-all text-xs text-[#A7B1BA]">{file?.name || "JPEG, PNG, or WebP"}</span>
                <input className="sr-only" type="file" accept="image/jpeg,image/png,image/webp" disabled={running}
                  onChange={(e) => { setFile(e.target.files?.[0] || null); setSelectedSample(""); }} />
              </label>
              <select
                aria-label="Verified sample"
                disabled={singleTask === "vehicle_damage"}
                value={selectedSample}
                onChange={(e) => {
                  setSelectedSample(e.target.value);
                  setFile(null);
                }}
                className="rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-1.5 text-xs text-[#F2F4F5]"
              >
                <option value="">Or choose verified sample...</option>
                {samplesData?.samples.map((s) => (
                  <option key={s.sample_id} value={String(s.sample_id)}>
                    {s.filename} (True: {s.true_label})
                  </option>
                ))}
              </select>
              <select
                aria-label="Grad-CAM target class"
                value={targetClass}
                onChange={(e) => setTargetClass(e.target.value)}
                className="rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-1.5 text-xs text-[#F2F4F5]"
              >
                <option value="">Grad-CAM: Predicted Class</option>
                {modelsInfo?.tasks.find((task) => task.task_type === singleTask)?.labels?.map((label, i) => (
                  <option key={label} value={String(i)}>Explain {label}</option>
                ))}
              </select>
              <button
                type="submit"
                disabled={running || (!file && selectedSample === "")}
                className="rs-btn-primary inline-flex items-center justify-center gap-2 px-3 py-1.5 text-xs disabled:opacity-50"
              >
                <Camera className="h-3.5 w-3.5" />
                {running ? "Analyzing..." : "Run Multi-Task Analysis"}
              </button>
            </form>
          )}

          {result && (
            <div className="space-y-6">
              <div className="rs-card p-4 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-semibold text-[#F2F4F5]">{result.original_filename}</div>
                    <div className="text-xs text-[#A7B1BA]">
                      Task: <strong className="text-[#F2F4F5]">{result.task_type}</strong>{result.model_version != null && ` · ${result.model_name || "Model"} v${result.model_version}`} &middot; Model Confidence:{" "}
                      <strong className="text-[#F2F4F5]">{(result.confidence * 100).toFixed(2)}%</strong> &middot; Grad-CAM Target:{" "}
                      <strong className="text-[#F2F4F5]">{result.target_class_explained}</strong> &middot; Layer:{" "}
                      <strong className="font-mono text-[#E04F45]">{result.target_layer}</strong>
                      {result.object_detections?.image_sha256 && <span title={result.object_detections.image_sha256}> · Image {result.object_detections.image_sha256.slice(0, 12)}</span>}
                      {result.object_detections?.gradcam_constant && <p>This target produced a uniform Grad-CAM map.</p>}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <StatusBadge status={result.predicted_class} />
                    <a
                      href={`/api/v1/images/analyses/${result.id}/gradcam?kind=overlay`}
                      download={`gradcam_overlay_${result.id}.png`}
                      className="inline-flex items-center gap-1 rounded-lg border border-[#253A4D] px-2.5 py-1 text-xs text-[#F2F4F5] hover:bg-[#1D3040]"
                    >
                      <Download className="h-3.5 w-3.5" /> Overlay PNG
                    </a>
                  </div>
                </div>

                <p className="text-xs text-[#A7B1BA]">
                  Prediction: {result.predicted_class} · Explanation target: {result.target_class_explained}
                  {result.probabilities?.[result.target_class_explained] != null &&
                    ` · Target probability: ${(100 * result.probabilities[result.target_class_explained]).toFixed(2)}%`}
                </p>
                <div className="flex flex-wrap gap-3 text-xs">
                  {Object.entries(result.probabilities || {}).map(([label, probability]) => (
                    <span key={label}>{label}: {(100 * probability).toFixed(2)}%</span>
                  ))}
                </div>
                {result.task_type === "vehicle_damage" && <p className="text-xs text-[#A7B1BA]">Visible damage alone cannot establish injury severity.</p>}
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  {(["original", "annotated", "heatmap", "overlay"] as const).filter((kind) => result.task_type !== "vehicle_damage" || kind !== "annotated").map((kind) => (
                    <div key={kind} className="rounded-lg border border-[#253A4D] bg-[#101820] p-2">
                      <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-[#A7B1BA]">
                        {kind === "annotated" ? "COCO Object Detection" : `Grad-CAM ${kind}`}
                      </div>
                      <img
                        src={`/api/v1/images/analyses/${result.id}/gradcam?kind=${kind}`}
                        alt={`${result.original_filename} ${kind}`}
                        className="h-48 w-full rounded object-contain"
                      />
                    </div>
                  ))}
                </div>
              </div>

              {result.structured_report && (
                <div className="rs-card p-5 space-y-4 text-xs">
                  <h2 className="text-base font-semibold text-[#F2F4F5]">
                    Evidence-Based Accident Investigation Report (A--F)
                  </h2>
                  <div className="grid gap-4 md:grid-cols-2">
                    <div className="rounded-lg border border-[#253A4D] bg-[#101820] p-3.5 space-y-2">
                      <div className="font-mono text-[10px] uppercase tracking-wider text-[#E04F45]">
                        B. What Is Visibly Happening
                      </div>
                      {Object.entries(result.structured_report.B_what_is_visibly_happening).map(([k, v]) => (
                        <div key={k} className="flex items-start justify-between gap-2 border-b border-[#253A4D]/50 pb-1.5">
                          <div>
                            <span className="capitalize text-[#A7B1BA]">{k.replace(/_/g, " ")}: </span>
                            <span className="text-[#F2F4F5]">{v.text}</span>
                          </div>
                          <StatusBadge status={v.tag} />
                        </div>
                      ))}
                    </div>

                    <div className="rounded-lg border border-[#253A4D] bg-[#101820] p-3.5 space-y-2">
                      <div className="font-mono text-[10px] uppercase tracking-wider text-[#E04F45]">
                        C. Vehicle Damage &amp; D. Safety Indicators
                      </div>
                      <div className="text-[#A7B1BA]">Affected Vehicle: <span className="text-[#F2F4F5]">{result.structured_report.C_vehicle_damage.affected_vehicle}</span></div>
                      <div className="text-[#A7B1BA]">Damaged Area: <span className="text-[#F2F4F5]">{result.structured_report.C_vehicle_damage.visible_damaged_area}</span></div>
                      <div className="text-[#A7B1BA]">Damage Category: <span className="text-[#F2F4F5]">{result.structured_report.C_vehicle_damage.damage_category}</span></div>
                      <div className="border-t border-[#253A4D]/60 pt-2 text-[#A7B1BA]">
                        Helmet Detection: <span className="text-amber-300">{result.structured_report.D_safety_indicators.helmet_visibility_and_detection}</span>
                      </div>
                      <div className="text-[#A7B1BA]">
                        Seatbelt Detection: <span className="text-amber-300">{result.structured_report.D_safety_indicators.seatbelt_visibility_and_detection}</span>
                      </div>
                    </div>

                    <div className="rounded-lg border border-[#253A4D] bg-[#101820] p-3.5 space-y-1.5">
                      <div className="font-mono text-[10px] uppercase tracking-wider text-[#E04F45]">
                        E. Possible Contributing Factors
                      </div>
                      {result.structured_report.E_possible_contributing_factors.map((f, i) => (
                        <div key={i} className="flex items-center justify-between gap-2">
                          <span className="text-[#A7B1BA]">
                            <strong className="text-[#F2F4F5]">{f.category}:</strong> {f.statement}
                          </span>
                          <StatusBadge status={f.tag} />
                        </div>
                      ))}
                    </div>

                    <div className="rounded-lg border border-[#253A4D] bg-[#101820] p-3.5 space-y-1.5">
                      <div className="font-mono text-[10px] uppercase tracking-wider text-[#E04F45]">
                        F. Unknown or Unverifiable Information
                      </div>
                      {Object.entries(result.structured_report.F_unknown_or_unverifiable_information).map(([k, v]) => (
                        <div key={k} className="text-[#A7B1BA]">
                          <span className="capitalize text-[#F2F4F5]">{k.replace(/_/g, " ")}: </span>
                          {v}
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </>
      )}

      {tab === "batch" && (
        <div className="space-y-6">
          {(user?.role === "ADMIN" || user?.role === "ANALYST") && (
            <div className="rs-card grid gap-4 p-4 md:grid-cols-2">
              <div className="space-y-3">
                <div className="text-sm font-semibold text-[#F2F4F5]">Run Held-Out Test Split Experiment (20+ Images)</div>
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={taskType}
                    onChange={(e) => setTaskType(e.target.value as "accident_scene" | "road_surface")}
                    className="rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-1.5 text-xs text-[#F2F4F5]"
                  >
                    <option value="accident_scene">Accident Scene Held-Out (24 Images)</option>
                    <option value="road_surface">Road Surface Held-Out (23 Images)</option>
                  </select>
                  <button
                    type="button"
                    disabled={running}
                    onClick={handleRunHeldOutBatch}
                    className="rs-btn-primary inline-flex items-center gap-2 px-4 py-2 text-xs disabled:opacity-50"
                  >
                    <FlaskConical className="h-3.5 w-3.5" />
                    {running ? "Processing Batch..." : "Run Held-Out Experiment"}
                  </button>
                </div>
              </div>
              <form onSubmit={handleBatchUpload} className="flex flex-col justify-between gap-3 border-t border-[#253A4D] pt-3 md:border-t-0 md:border-l md:pl-4 md:pt-0">
                <div className="text-sm font-semibold text-[#F2F4F5]">Custom Multi-Image Batch Upload</div>
                <div className="flex flex-wrap items-center gap-2">
                  <input type="file" multiple accept="image/jpeg,image/png,image/webp" onChange={(e) => setBatchFiles(e.target.files)} className="text-xs text-[#A7B1BA]" />
                  <button type="submit" disabled={running || !batchFiles} className="rounded-lg border border-[#253A4D] px-3 py-1.5 text-xs text-[#F2F4F5] hover:bg-[#1D3040] disabled:opacity-50">
                    Upload &amp; Analyze
                  </button>
                </div>
              </form>
            </div>
          )}

          {shownExp && (
            <div className="space-y-4">
              <div className="grid gap-4 sm:grid-cols-4">
                <StatCard label="Images Processed" value={`${shownExp.total_processed} / ${shownExp.total_selected}`} hint={shownExp.dataset_source} />
                <StatCard label="Test Accuracy" value={shownExp.metrics.accuracy != null ? `${(shownExp.metrics.accuracy * 100).toFixed(1)}%` : "N/A"} hint={`Model v${shownExp.model_version}`} />
                <StatCard label="Macro-F1" value={shownExp.metrics.macro_f1 != null ? shownExp.metrics.macro_f1.toFixed(4) : "N/A"} />
                <StatCard label="Failed Images" value={shownExp.failed_count} />
              </div>

              <div className="rs-card flex flex-wrap items-center justify-between gap-3 p-3">
                <div className="flex items-center gap-2">
                  <Search className="h-4 w-4 text-[#A7B1BA]" />
                  <input type="text" placeholder="Search filename..." value={searchQ} onChange={(e) => setSearchQ(e.target.value)} className="rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1 text-xs text-[#F2F4F5]" />
                </div>
                <select value={filterCls} onChange={(e) => setFilterCls(e.target.value)} className="rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1 text-xs text-[#F2F4F5]">
                  <option value="ALL">All Predicted Classes</option>
                  <option value="ACCIDENT">Accident</option>
                  <option value="NON_ACCIDENT">Non_Accident</option>
                  <option value="PLAIN">Plain</option>
                  <option value="POTHOLE">Pothole</option>
                </select>
              </div>

              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {filteredItems.map((it) => (
                  <div key={it.analysis_id} onClick={() => openExperimentItem(it.analysis_id)} className="rs-card cursor-pointer p-3 hover:border-[#E04F45]/50">
                    <img src={`/api/v1/images/analyses/${it.analysis_id}/gradcam?kind=overlay`} alt={it.filename} className="h-36 w-full rounded bg-[#101820] object-contain" />
                    <div className="mt-2 truncate text-xs font-medium text-[#F2F4F5]">{it.filename}</div>
                    <div className="mt-1 flex items-center justify-between text-[11px]">
                      <StatusBadge status={it.predicted_class} />
                      <span className="text-[#A7B1BA]">{(it.confidence * 100).toFixed(1)}%</span>
                    </div>
                    {it.vehicles_detected != null && (
                      <div className="mt-1 text-[11px] text-[#A7B1BA]">
                        Vehicles: {it.vehicles_detected} &middot; People: {it.people_detected ?? 0}
                      </div>
                    )}
                    {it.ground_truth && (
                      <div className="mt-1 text-[11px] text-[#A7B1BA]">
                        True: {it.ground_truth} &middot;{" "}
                        <span className={it.is_correct ? "text-emerald-400" : "text-[#E04F45]"}>
                          {it.is_correct ? "Correct" : "Incorrect"}
                        </span>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
