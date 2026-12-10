import React, { useEffect, useState } from "react";
import { apiRequest } from "../lib/api";
import { ErrorAlert } from "./UiPrimitives";
import { CsvMappingFields, readMapping } from "./CsvMappingFields";

interface Attribution {
  base_value: number;
  model_output: number;
  additivity_residual: number;
  contributions: Array<{ feature: string; shap_value: number }>;
}

interface BatchRow {
  row_id: string;
  source_row: number;
  status: string;
  reason?: string;
  predicted_severity?: string;
  actual_label?: string;
  probabilities?: Record<string, number>;
  explanation_status?: string;
  correct?: boolean;
  warnings?: string[];
  explanation?: { classes?: Record<number, Attribution>; explained_class_index?: number };
}

interface BatchResult {
  predictions: BatchRow[];
  duration_sec: number;
  metrics: { accuracy: number; macro_f1: number } | null;
  class_summaries: Record<string, { samples: number; features: Array<{ name: string; mean_absolute_shap: number }> }>;
}

const labels = ["Minor", "Serious", "Fatal"];

function download(content: string, name: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function BatchPrediction({ modelId }: { modelId: string }) {
  const [file, setFile] = useState<File>();
  const [result, setResult] = useState<BatchResult | null>(null);
  const [selected, setSelected] = useState<BatchRow | null>(null);
  const [selectedClass, setClass] = useState(0);
  const [page, setPage] = useState(0);
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("all");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [jobId, setJobId] = useState("");
  const [progress, setProgress] = useState(0);
  const rows = (result?.predictions || []).filter((row) =>
    (filter === "all" || (filter === "incorrect" ? row.correct === false : row.status === "rejected"))
    && [row.row_id, row.source_row, row.predicted_severity, row.actual_label].some((value) => String(value ?? "").toLowerCase().includes(search.toLowerCase())));
  const attribution = selected?.explanation?.classes?.[selectedClass];
  let running = attribution?.base_value ?? 0;
  const waterfall = attribution?.contributions.map((item) => {
    const start = running;
    running += item.shap_value;
    return { ...item, start, end: running };
  }) ?? [];
  const minimum = Math.min(0, ...waterfall.map((item) => item.end));
  const maximum = Math.max(1, ...waterfall.map((item) => item.end));
  const range = maximum - minimum;

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    setError("");
    setBusy(true);
    setSelected(null);
    try {
      const body = new FormData();
      body.append("file", new FormData(form).get("file") as File);
      body.append("mapping", JSON.stringify(readMapping(form)));
      const job = await apiRequest<{ job_id: string }>(`/predictions/batch-jobs?model_id=${encodeURIComponent(modelId)}`, {
        method: "POST", body,
      });
      setProgress(0);
      setJobId(job.job_id);
      setPage(0);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Batch prediction failed");
      setBusy(false);
    }
  }

  useEffect(() => {
    if (!jobId) return;
    let mounted = true;
    const interval = setInterval(async () => {
      try {
        const job = await apiRequest<{ status: string; progress: number; error_message?: string; result?: BatchResult }>(
          `/predictions/batch-jobs/${jobId}`,
        );
        if (!mounted) return;
        setProgress(job.progress);
        if (job.result) setResult(job.result);
        if (["FAILED", "CANCELLED", "COMPLETED"].includes(job.status)) {
          setError(job.error_message || (job.status === "CANCELLED" ? "Batch cancelled" : ""));
          setJobId("");
          setBusy(false);
        }
      } catch (failure) {
        if (!mounted) return;
        setError(failure instanceof Error ? failure.message : "Could not load batch status");
        setJobId("");
        setBusy(false);
      }
    }, 1500);
    return () => { mounted = false; clearInterval(interval); };
  }, [jobId]);

  function exportCsv() {
    const values = (result?.predictions || []).map((row) => [
      row.row_id, row.status, row.actual_label, row.predicted_severity, ...labels.map((label) => row.probabilities?.[label]),
      row.explanation_status, row.reason,
    ]);
    const csv = [ ["row_id", "status", "actual", "predicted", ...labels, "explanation", "reason"], ...values ]
      .map((row) => row.map((value) => `"${String(value ?? "").replaceAll('"', '""')}"`).join(",")).join("\n");
    download(csv, "batch-predictions.csv", "text/csv");
  }

  return <section className="rs-card space-y-4 p-4">
    <form onSubmit={submit} className="space-y-3">
      <label className="block">Unseen CSV <input name="file" type="file" accept=".csv,.txt" required onChange={(event) => setFile(event.target.files?.[0])} /></label>
      <CsvMappingFields file={file} />
      <button className="rs-btn-primary px-3 py-2" disabled={!modelId || busy}>{busy ? `Predicting and explaining rows · ${Math.round(progress * 100)}%` : "Predict and explain CSV"}</button>
    </form>
    {error && <ErrorAlert message={error} />}
    {result && <>
      <p>{result.predictions.length} rows · {result.predictions.filter((row) => row.explanation_status === "complete").length} explained · {result.duration_sec.toFixed(2)} s</p>
      {result.metrics && <p>Labelled rows · Accuracy {result.metrics.accuracy} · Macro F1 {result.metrics.macro_f1}</p>}
      <div className="flex flex-wrap gap-3">
        <button className="rs-btn-primary px-3 py-1" onClick={exportCsv}>Export CSV</button>
        <button className="rs-btn-primary px-3 py-1" onClick={() => download(JSON.stringify(result, null, 2), "batch-explanations.json", "application/json")}>Export explanations</button>
        <select className="bg-slate-950" aria-label="Filter rows" value={filter} onChange={(e) => { setFilter(e.target.value); setPage(0); }}>
          <option value="all">All rows</option><option value="incorrect">Misclassified</option><option value="rejected">Rejected</option>
        </select>
      </div>
      <details><summary>Dataset SHAP by class</summary>
        {Object.entries(result.class_summaries).map(([label, summary]) => <div key={label} className="mt-2">
          <h3>{label} · {summary.samples} explained records</h3>
          <ul>{summary.features.slice(0, 10).map((feature) =>
            <li key={feature.name}>{feature.name} · {feature.mean_absolute_shap.toFixed(5)} mean |SHAP|</li>)}</ul>
        </div>)}
      </details>
      <label>Find records <input className="bg-slate-950 p-2" value={search} onChange={(event) => { setSearch(event.target.value); setPage(0); }} /></label>
      <div className="overflow-x-auto"><table className="w-full text-left text-sm">
        <thead><tr>{["Row", "Actual", "Predicted", ...labels, "Explanation"].map((label) => <th key={label}>{label}</th>)}</tr></thead>
        <tbody>{rows.slice(page * 20, (page + 1) * 20).map((row) => <tr key={row.row_id}>
          <td><button className="underline" onClick={() => { setSelected(row); setClass(row.explanation?.explained_class_index ?? 0); }}>{row.source_row}</button></td>
          <td>{row.actual_label ?? "—"}</td><td>{row.predicted_severity ?? "—"}</td>
          {labels.map((label) => <td key={label}>{row.probabilities?.[label]?.toFixed(4) ?? "—"}</td>)}
          <td>{row.explanation_status ?? row.status}</td>
        </tr>)}</tbody>
      </table></div>
      <div className="flex gap-4"><button disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button><span>Page {page + 1}</span><button disabled={(page + 1) * 20 >= rows.length} onClick={() => setPage(page + 1)}>Next</button></div>
      {selected && <div className="space-y-2 border-t border-slate-700 pt-3">
        <h3>Row {selected.source_row}</h3>
        {selected.reason && <p>{selected.reason}</p>}
        {selected.warnings?.map((warning) => <p key={warning}>{warning}</p>)}
        {attribution && <>
          <label>Explained class <select className="bg-slate-950" value={selectedClass} onChange={(e) => setClass(Number(e.target.value))}>
            {labels.map((label, index) => <option key={label} value={index}>{label}</option>)}
          </select></label>
          <p>Baseline {attribution.base_value.toFixed(4)} · Output {attribution.model_output.toFixed(4)} · Residual {attribution.additivity_residual.toExponential(2)}</p>
          {waterfall.map(({ feature, shap_value, start, end }) => <div key={feature} className="grid grid-cols-3 items-center gap-2">
            <span>{feature}</span><span>{shap_value >= 0 ? "+" : ""}{shap_value.toFixed(5)}</span>
            <span className="relative block h-3 bg-slate-800" title={`Cumulative probability ${start.toFixed(5)} → ${end.toFixed(5)}`}>
              <span className={shap_value >= 0 ? "absolute h-3 bg-sky-400" : "absolute h-3 bg-orange-400"}
                style={{ left: `${(Math.min(start, end) - minimum) / range * 100}%`,
                  width: `${Math.abs(shap_value) / range * 100}%` }} />
            </span>
          </div>)}
        </>}
      </div>}
    </>}
  </section>;
}
