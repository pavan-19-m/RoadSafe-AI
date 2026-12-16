import { useQuery } from "@tanstack/react-query";
import React, { useState } from "react";
import { Upload, Download, FileSpreadsheet } from "lucide-react";
import { apiRequest, ApiError } from "../lib/api";
import { EmptyState, ErrorAlert, PageHeader, StatusBadge } from "../components/UiPrimitives";

interface BatchRow {
  row_index: number;
  predicted_severity?: string;
  confidence?: number;
  probabilities?: Record<string, number>;
  status?: string;
  reason?: string;
}

interface BatchStatus {
  status: string;
  processed_rows: number;
  total_rows: number;
  model_name?: string;
  model_version: number;
  error_message?: string;
  metrics?: { accuracy: number; macro_f1: number; test_samples: number };
}

export function BatchPredictionPage() {
  const [file, setFile] = useState<File | null>(null);
  const [modelType, setModelType] = useState("haka");
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [jobId, setJobId] = useState("");
  const [offset, setOffset] = useState(0);
  const { data: job, error: statusError, refetch } = useQuery({
    queryKey: ["prediction-job", jobId],
    enabled: Boolean(jobId),
    queryFn: () => apiRequest<BatchStatus>(`/predictions/batch-jobs/${jobId}`),
    refetchInterval: (query) => !query.state.data || ["QUEUED", "RUNNING"].includes(query.state.data.status) ? 1200 : false,
  });
  const { data: result, error: pageError } = useQuery({
    queryKey: ["prediction-page", jobId, offset, job?.processed_rows],
    enabled: Boolean(job?.processed_rows),
    queryFn: () => apiRequest<{ predictions: BatchRow[] }>(`/predictions/batch-jobs/${jobId}/results?offset=${offset}`),
  });
  const active = Boolean(jobId) && (!job || ["QUEUED", "RUNNING"].includes(job.status));

  const jobAction = async (action: "cancel" | "resume") => {
    setLoading(true);
    setErr(null);
    try {
      const path = action === "cancel" ? `/training/${jobId}/cancel` : `/predictions/batch-jobs/${jobId}/resume`;
      await apiRequest(path, { method: "POST" });
      await refetch();
    } catch (error) {
      setErr(error instanceof Error ? error.message : "Batch action failed");
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) {
      setErr("Please select a CSV or Excel file first.");
      return;
    }
    setLoading(true);
    setErr(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await apiRequest<{ job_id: string }>(`/predictions/batch-jobs?model_type=${encodeURIComponent(modelType)}&include_shap=false`, {
        method: "POST",
        body: fd,
      });
      setOffset(0);
      setJobId(res.job_id);
    } catch (error) {
      setErr(error instanceof ApiError ? error.message : "Batch prediction failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="CSV Batch Severity Prediction"
        subtitle="Upload a CSV or Excel workbook to predict severity and export results."
      />

      {(err || job?.error_message || statusError?.message || pageError?.message) &&
        <ErrorAlert message={err || job?.error_message || statusError?.message || pageError?.message || ""} />}

      <form onSubmit={handleSubmit} className="rs-card flex flex-wrap items-center justify-between gap-4 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-dashed border-[#253A4D] bg-[#101820] px-3 py-2 text-xs text-[#F2F4F5] hover:border-[#E04F45]">
            <Upload className="h-4 w-4 text-[#E04F45]" />
            <span>{file ? file.name : "Choose CSV or Excel File"}</span>
            <input
              type="file"
              accept=".csv,.xlsx,text/csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
              className="hidden"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
          </label>
          <select
            value={modelType}
            onChange={(e) => setModelType(e.target.value)}
            className="rounded border border-[#253A4D] bg-[#101820] px-3 py-2 text-xs text-[#F2F4F5]"
          >
            <option value="haka">Proposed HAKA</option>
            <option value="standalone_kan">Standalone KAN</option>
            <option value="gradient_boosting">Gradient Boosting</option>
            <option value="logistic_regression">Logistic Regression</option>
          </select>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="submit"
            disabled={loading || active || !file}
            className="rs-btn-primary inline-flex items-center gap-2 px-4 py-2 text-xs disabled:opacity-50"
          >
            <FileSpreadsheet className="h-3.5 w-3.5" />
            {loading || active ? "Processing Batch..." : "Run Batch Prediction"}
          </button>
          {job?.status === "COMPLETED" && (
            <a href={`/api/v1/predictions/batch-jobs/${jobId}/export`}
              className="inline-flex items-center gap-2 rounded-lg border border-[#253A4D] px-3 py-2 text-xs">
              <Download className="h-3.5 w-3.5" /> Export CSV
            </a>
          )}
          {job?.status === "RUNNING" && <button type="button" disabled={loading} onClick={() => void jobAction("cancel")}>Cancel</button>}
          {job && ["CANCELLED", "FAILED", "INTERRUPTED"].includes(job.status) &&
            <button type="button" disabled={loading} onClick={() => void jobAction("resume")}>Resume</button>}
        </div>
      </form>

      {job && <p role="status" className="text-sm">{job.status} · {job.processed_rows.toLocaleString()} / {job.total_rows.toLocaleString()} rows
        {job.metrics && <> · Accuracy {(job.metrics.accuracy * 100).toFixed(1)}% on {job.metrics.test_samples} labelled rows</>}</p>}
      {!result ? (
        <EmptyState
          title="No batch predictions run yet"
          description="Select a CSV matching the RTA or Indian roads feature schema and click Run Batch Prediction."
        />
      ) : (
        <div className="rs-card overflow-x-auto p-4">
          <div className="mb-3 flex items-center justify-between text-xs text-[#A7B1BA]">
            <span>
              Processed <strong className="text-[#F2F4F5]">{job?.processed_rows}</strong> rows using{" "}
              <strong className="text-[#F2F4F5]">{job?.model_name ?? modelType} (v{job?.model_version})</strong>
            </span>
          </div>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#253A4D] text-[#A7B1BA]">
                <th className="py-2">Row</th>
                <th className="py-2">Predicted Severity</th>
                <th className="py-2">Confidence</th>
                <th className="py-2">P(Minor)</th>
                <th className="py-2">P(Serious)</th>
                <th className="py-2">P(Fatal)</th>
              </tr>
            </thead>
            <tbody>
              {result.predictions.map((r) => (
                <tr key={r.row_index} className="border-b border-[#253A4D]/50">
                  <td className="py-2 font-mono text-[#A7B1BA]">{r.row_index}</td>
                  <td className="py-2" title={r.reason}><StatusBadge status={r.predicted_severity ?? "Rejected"} /></td>
                  <td className="py-2 font-mono">{r.confidence == null ? "N/A" : `${(r.confidence * 100).toFixed(1)}%`}</td>
                  <td className="py-2 font-mono text-[#A7B1BA]">{r.probabilities ? `${((r.probabilities["Minor"] ?? 0) * 100).toFixed(1)}%` : "N/A"}</td>
                  <td className="py-2 font-mono text-[#A7B1BA]">{r.probabilities ? `${((r.probabilities["Serious"] ?? 0) * 100).toFixed(1)}%` : "N/A"}</td>
                  <td className="py-2 font-mono text-[#A7B1BA]">{r.probabilities ? `${((r.probabilities["Fatal"] ?? 0) * 100).toFixed(1)}%` : "N/A"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-3 flex gap-4 text-xs">
            <button disabled={offset === 0} onClick={() => setOffset(offset - 100)}>Previous</button>
            <span>Page {offset / 100 + 1}</span>
            <button disabled={offset + 100 >= (job?.processed_rows ?? 0)} onClick={() => setOffset(offset + 100)}>Next</button>
          </div>
        </div>
      )}
    </div>
  );
}
