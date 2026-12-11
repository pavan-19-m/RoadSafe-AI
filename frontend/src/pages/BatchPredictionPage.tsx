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

interface BatchResponse {
  count: number;
  model_name: string;
  model_version: number;
  model_type: string;
  predictions: BatchRow[];
}

export function BatchPredictionPage() {
  const [file, setFile] = useState<File | null>(null);
  const [modelType, setModelType] = useState("haka");
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [result, setResult] = useState<BatchResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) {
      setErr("Please select a CSV file first.");
      return;
    }
    setLoading(true);
    setErr(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await apiRequest<BatchResponse>(`/predictions/batch?model_type=${encodeURIComponent(modelType)}&include_shap=false`, {
        method: "POST",
        body: fd,
      });
      setResult(res);
    } catch (error) {
      setErr(error instanceof ApiError ? error.message : "Batch prediction failed");
    } finally {
      setLoading(false);
    }
  };

  const downloadCsv = () => {
    if (!result) return;
    const headers = ["row_index", "predicted_severity", "confidence", "prob_minor", "prob_serious", "prob_fatal"];
    const lines = [headers.join(",")];
    for (const r of result.predictions) {
      lines.push([
        r.row_index,
        r.predicted_severity ?? "Rejected",
        r.confidence ?? "",
        r.probabilities?.["Minor"] ?? "",
        r.probabilities?.["Serious"] ?? "",
        r.probabilities?.["Fatal"] ?? "",
      ].join(","));
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `roadsafe_batch_${result.model_type}_v${result.model_version}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="CSV Batch Severity Prediction"
        subtitle="Upload a tabular CSV file for validated batch inference and export predictions."
      />

      {err && <ErrorAlert message={err} />}

      <form onSubmit={handleSubmit} className="rs-card flex flex-wrap items-center justify-between gap-4 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-dashed border-[#253A4D] bg-[#101820] px-3 py-2 text-xs text-[#F2F4F5] hover:border-[#E04F45]">
            <Upload className="h-4 w-4 text-[#E04F45]" />
            <span>{file ? file.name : "Choose CSV File"}</span>
            <input
              type="file"
              accept=".csv,text/csv"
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
            disabled={loading || !file}
            className="rs-btn-primary inline-flex items-center gap-2 px-4 py-2 text-xs disabled:opacity-50"
          >
            <FileSpreadsheet className="h-3.5 w-3.5" />
            {loading ? "Processing Batch..." : "Run Batch Prediction"}
          </button>
          {result && (
            <button
              type="button"
              onClick={downloadCsv}
              className="inline-flex items-center gap-2 rounded-lg border border-[#253A4D] px-3 py-2 text-xs text-[#F2F4F5] hover:border-[#E04F45]"
            >
              <Download className="h-3.5 w-3.5" />
              Export CSV
            </button>
          )}
        </div>
      </form>

      {!result ? (
        <EmptyState
          title="No batch predictions run yet"
          description="Select a CSV matching the RTA or Indian roads feature schema and click Run Batch Prediction."
        />
      ) : (
        <div className="rs-card overflow-x-auto p-4">
          <div className="mb-3 flex items-center justify-between text-xs text-[#A7B1BA]">
            <span>
              Processed <strong className="text-[#F2F4F5]">{result.count}</strong> rows using{" "}
              <strong className="text-[#F2F4F5]">{result.model_name} (v{result.model_version})</strong>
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
              {result.predictions.slice(0, 100).map((r) => (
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
          {result.predictions.length > 100 && (
            <p className="mt-2 text-[11px] text-[#A7B1BA]">Showing first 100 rows. Use Export CSV for all {result.count} rows.</p>
          )}
        </div>
      )}
    </div>
  );
}
