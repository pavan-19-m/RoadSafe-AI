import React, { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Camera, Download, FlaskConical, Layers, Search } from "lucide-react";
import { apiRequest, ApiError } from "../lib/api";
import { useAuth } from "../lib/auth";
import { ErrorAlert, PageHeader, StatCard, StatusBadge } from "../components/UiPrimitives";

interface ImageSample {
  sample_id: number;
  filename: string;
  true_label: string;
}

interface StructuredReport {
  A_incident_overview: Record<string, unknown>;
  B_what_is_visibly_happening: { observations: string[]; scope_note: string };
  C_possible_contributing_factors: Array<{ factor: string; evidence: string; confidence: string; evidence_type: string }>;
  D_vehicle_analysis: Record<string, unknown>;
  E_occupant_and_people_analysis: Record<string, unknown>;
  F_road_and_environment: Record<string, unknown>;
  G_severity_analysis: Record<string, unknown>;
  H_explanation: Record<string, string>;
  I_summary: { observed_summary: string; hypotheses_and_unknowns: string };
}

interface ImageAnalysisRes {
  id: string;
  original_filename: string;
  predicted_class: string;
  target_class_explained: string;
  confidence: number;
  probabilities: Record<string, number>;
  target_layer: string;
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
  metrics: {
    has_ground_truth?: boolean;
    accuracy?: number;
    macro_precision?: number;
    macro_recall?: number;
    macro_f1?: number;
    confusion_matrix?: number[][];
  };
  items: Array<{
    analysis_id: string;
    filename: string;
    ground_truth: string | null;
    predicted_class: string;
    confidence: number;
    is_correct: boolean | null;
  }>;
  created_at: string;
}

export function ImagesPage() {
  const { user } = useAuth();
  const qc = useQueryClient();
  const [tab, setTab] = useState<"single" | "batch">("single");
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
    queryKey: ["image-samples"],
    queryFn: () => apiRequest<{ samples: ImageSample[] }>("/images/samples"),
  });

  const { data: experiments } = useQuery({
    queryKey: ["image-experiments"],
    queryFn: () => apiRequest<BatchExperiment[]>("/images/experiments"),
  });

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    setRunning(true);
    try {
      const qs = new URLSearchParams();
      if (!file && selectedSample !== "") qs.set("sample_id", selectedSample);
      if (targetClass !== "") qs.set("target_class", targetClass);
      const fd = new FormData();
      if (file) fd.append("file", file);
      const res = await apiRequest<ImageAnalysisRes>(`/images/analyze?${qs.toString()}`, {
        method: "POST",
        body: file ? fd : undefined,
      });
      setResult(res);
      await qc.invalidateQueries({ queryKey: ["image-analyses"] });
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
        "/images/batch-analyze?use_heldout_test=true&name=Held-Out%2023-Image%20Experiment",
        { method: "POST" }
      );
      setActiveExp(exp);
      await qc.invalidateQueries({ queryKey: ["image-experiments"] });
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
        "/images/batch-analyze?name=Custom%20Batch%20Analysis",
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
        title="Road Hazard CNN, Structured Report &amp; Grad-CAM"
        subtitle="Binary road surface hazard analysis (Plain vs Pothole) with 9-section structured report and 20+ image batch experiments."
        actions={
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => setTab("single")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium ${
                tab === "single" ? "bg-teal-600 text-white" : "border border-slate-700 text-slate-300"
              }`}
            >
              <Camera className="h-3.5 w-3.5" /> Single Image &amp; Report
            </button>
            <button
              type="button"
              onClick={() => setTab("batch")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium ${
                tab === "batch" ? "bg-teal-600 text-white" : "border border-slate-700 text-slate-300"
              }`}
            >
              <Layers className="h-3.5 w-3.5" /> Batch Experiment (20+ Images)
            </button>
          </div>
        }
      />

      {err && <ErrorAlert message={err} />}

      {tab === "single" && (
        <>
          {(user?.role === "ADMIN" || user?.role === "ANALYST") && (
            <form onSubmit={handleAnalyze} className="grid gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 sm:grid-cols-4">
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
                className="text-xs text-slate-300 file:mr-3 file:rounded-md file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:text-teal-300"
              />
              <select
                value={selectedSample}
                onChange={(e) => {
                  setSelectedSample(e.target.value);
                  setFile(null);
                }}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100"
              >
                <option value="">Or choose verified sample...</option>
                {samplesData?.samples.map((s) => (
                  <option key={s.sample_id} value={String(s.sample_id)}>
                    {s.filename} (True: {s.true_label})
                  </option>
                ))}
              </select>
              <select
                value={targetClass}
                onChange={(e) => setTargetClass(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100"
              >
                <option value="">Explain Predicted Class</option>
                <option value="0">Force Class: Plain (0)</option>
                <option value="1">Force Class: Pothole (1)</option>
              </select>
              <button
                type="submit"
                disabled={running || (!file && selectedSample === "")}
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-teal-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-teal-500 disabled:opacity-50"
              >
                <Camera className="h-3.5 w-3.5" />
                {running ? "Analyzing..." : "Classify & Generate Report"}
              </button>
            </form>
          )}

          {result && (
            <div className="space-y-6">
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-semibold text-slate-100">{result.original_filename}</div>
                    <div className="text-xs text-slate-400">
                      Confidence: {(result.confidence * 100).toFixed(2)}% &middot; Explained: {result.target_class_explained} &middot; Layer: {result.target_layer}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <StatusBadge status={result.predicted_class} />
                    <a
                      href={`/api/v1/images/analyses/${result.id}/gradcam?kind=overlay`}
                      download={`gradcam_overlay_${result.id}.png`}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-800"
                    >
                      <Download className="h-3.5 w-3.5" /> Download Overlay
                    </a>
                  </div>
                </div>

                <div className="grid gap-4 sm:grid-cols-3">
                  {(["original", "heatmap", "overlay"] as const).map((kind) => (
                    <div key={kind} className="rounded-lg border border-slate-800 bg-slate-950 p-2">
                      <div className="mb-1.5 text-xs font-medium capitalize text-slate-400">{kind}</div>
                      <img
                        src={`/api/v1/images/analyses/${result.id}/gradcam?kind=${kind}`}
                        alt={`Grad-CAM ${kind}`}
                        className="h-52 w-full rounded object-contain"
                      />
                    </div>
                  ))}
                </div>
              </div>

              {result.structured_report && (
                <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4 text-xs">
                  <h2 className="text-base font-semibold text-slate-100">Structured Accident Image Analysis Report</h2>
                  <div className="grid gap-4 md:grid-cols-2">
                    <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                      <div className="font-semibold text-teal-300">B. What Is Visibly Happening</div>
                      <ul className="mt-2 list-disc pl-4 space-y-1 text-slate-300">
                        {result.structured_report.B_what_is_visibly_happening.observations.map((o, i) => (
                          <li key={i}>{o}</li>
                        ))}
                      </ul>
                      <p className="mt-2 text-[11px] text-slate-500">
                        {result.structured_report.B_what_is_visibly_happening.scope_note}
                      </p>
                    </div>
                    <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                      <div className="font-semibold text-teal-300">C. Possible Contributing Factors</div>
                      <div className="mt-2 space-y-2">
                        {result.structured_report.C_possible_contributing_factors.map((f, i) => (
                          <div key={i} className="rounded border border-slate-800 p-2">
                            <div className="flex items-center justify-between">
                              <span className="font-medium text-slate-200">{f.factor}</span>
                              <StatusBadge status={f.evidence_type} />
                            </div>
                            <div className="mt-1 text-slate-400">{f.evidence} ({f.confidence})</div>
                          </div>
                        ))}
                      </div>
                    </div>
                    <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                      <div className="font-semibold text-teal-300">D. Vehicle Analysis &amp; F. Road Environment</div>
                      <div className="mt-2 space-y-1 text-slate-300">
                        <div>Vehicles: {String(result.structured_report.D_vehicle_analysis.vehicles_detected)}</div>
                        <div>Road Surface: {String(result.structured_report.F_road_and_environment.road_surface)}</div>
                        <div>Weather: {String(result.structured_report.F_road_and_environment.weather_indicators)}</div>
                      </div>
                    </div>
                    <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                      <div className="font-semibold text-teal-300">E. Occupant Analysis &amp; I. Summary</div>
                      <div className="mt-2 space-y-1 text-slate-300">
                        <div>Visible People: {String(result.structured_report.E_occupant_and_people_analysis.visible_people_count)}</div>
                        <div>Injury Status: {String(result.structured_report.E_occupant_and_people_analysis.injury_indicators)}</div>
                        <div className="text-amber-300/90">{String(result.structured_report.E_occupant_and_people_analysis.safety_notice)}</div>
                        <div className="pt-1 text-slate-200">{result.structured_report.I_summary.observed_summary}</div>
                      </div>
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
            <div className="grid gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4 md:grid-cols-2">
              <div className="flex flex-col justify-between gap-3">
                <div>
                  <div className="text-sm font-semibold text-slate-100">Held-Out Test Split Experiment (23 Images)</div>
                  <p className="mt-1 text-xs text-slate-400">
                    Runs RoadHazardCNN + Grad-CAM on all 23 unseen held-out test images and computes real evaluation metrics.
                  </p>
                </div>
                <button
                  type="button"
                  disabled={running}
                  onClick={handleRunHeldOutBatch}
                  className="inline-flex w-fit items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-xs font-semibold text-white hover:bg-teal-500 disabled:opacity-50"
                >
                  <FlaskConical className="h-3.5 w-3.5" />
                  {running ? "Running Batch..." : "Run 23-Image Held-Out Experiment"}
                </button>
              </div>
              <form onSubmit={handleBatchUpload} className="flex flex-col justify-between gap-3 border-t border-slate-800 pt-3 md:border-t-0 md:border-l md:pl-4 md:pt-0">
                <div>
                  <div className="text-sm font-semibold text-slate-100">Custom Multi-Image Batch Upload</div>
                  <p className="mt-1 text-xs text-slate-400">Select multiple JPG/PNG/WEBP files for batch Grad-CAM processing.</p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <input
                    type="file"
                    multiple
                    accept="image/jpeg,image/png,image/webp"
                    onChange={(e) => setBatchFiles(e.target.files)}
                    className="text-xs text-slate-300"
                  />
                  <button
                    type="submit"
                    disabled={running || !batchFiles}
                    className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-50"
                  >
                    Upload &amp; Analyze Batch
                  </button>
                </div>
              </form>
            </div>
          )}

          {shownExp && (
            <div className="space-y-4">
              <div className="grid gap-4 sm:grid-cols-4">
                <StatCard label="Images Processed" value={`${shownExp.total_processed} / ${shownExp.total_selected}`} hint={shownExp.dataset_source} />
                <StatCard label="Test Accuracy" value={shownExp.metrics.accuracy != null ? `${(shownExp.metrics.accuracy * 100).toFixed(1)}%` : "N/A"} hint={`CNN v${shownExp.model_version}`} />
                <StatCard label="Macro-F1" value={shownExp.metrics.macro_f1 != null ? shownExp.metrics.macro_f1.toFixed(4) : "N/A"} />
                <StatCard label="Failed Images" value={shownExp.failed_count} />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-3">
                <div className="flex items-center gap-2">
                  <Search className="h-4 w-4 text-slate-400" />
                  <input
                    type="text"
                    placeholder="Search filename..."
                    value={searchQ}
                    onChange={(e) => setSearchQ(e.target.value)}
                    className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200"
                  />
                </div>
                <select
                  value={filterCls}
                  onChange={(e) => setFilterCls(e.target.value)}
                  className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200"
                >
                  <option value="ALL">All Predicted Classes</option>
                  <option value="PLAIN">Plain</option>
                  <option value="POTHOLE">Pothole</option>
                </select>
              </div>

              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {filteredItems.map((it) => (
                  <div
                    key={it.analysis_id}
                    onClick={() => openExperimentItem(it.analysis_id)}
                    className="cursor-pointer rounded-xl border border-slate-800 bg-slate-900/70 p-3 hover:border-teal-500/40"
                  >
                    <img
                      src={`/api/v1/images/analyses/${it.analysis_id}/gradcam?kind=overlay`}
                      alt={it.filename}
                      className="h-36 w-full rounded bg-slate-950 object-contain"
                    />
                    <div className="mt-2 truncate text-xs font-medium text-slate-200">{it.filename}</div>
                    <div className="mt-1 flex items-center justify-between text-[11px]">
                      <StatusBadge status={it.predicted_class} />
                      <span className="text-slate-400">{(it.confidence * 100).toFixed(1)}%</span>
                    </div>
                    {it.ground_truth && (
                      <div className="mt-1 text-[11px] text-slate-400">
                        True: {it.ground_truth} &middot;{" "}
                        <span className={it.is_correct ? "text-emerald-400" : "text-rose-400"}>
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
