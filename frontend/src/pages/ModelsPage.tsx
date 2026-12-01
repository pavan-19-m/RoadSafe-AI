import React, { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend } from "recharts";
import { Play, Square } from "lucide-react";
import { apiRequest, ApiError } from "../lib/api";
import { useAuth } from "../lib/auth";
import { EmptyState, ErrorAlert, LoadingSkeleton, PageHeader, StatusBadge } from "../components/UiPrimitives";

interface ModelItem {
  id: string;
  name: string;
  model_type: string;
  architecture: string;
  version: number;
  status: string;
  training_duration_sec?: number;
  metrics: {
    accuracy?: number;
    macro_f1?: number;
    weighted_f1?: number;
    macro_precision?: number;
    macro_recall?: number;
    confusion_matrix?: number[][];
    test_samples?: number;
  };
}

interface JobItem {
  id: string;
  model_type: string;
  status: string;
  progress: number;
  logs: string[];
  error_message?: string | null;
}

export function ModelsPage() {
  const { user } = useAuth();
  const qc = useQueryClient();
  const [datasetId, setDatasetId] = useState("");
  const [epochs, setEpochs] = useState(12);
  const [lr, setLr] = useState(0.001);
  const [err, setErr] = useState<string | null>(null);

  const { data: datasets } = useQuery({
    queryKey: ["datasets"],
    queryFn: () => apiRequest<Array<{ id: string; name: string }>>("/datasets"),
  });

  const { data: models, isLoading } = useQuery({
    queryKey: ["models"],
    queryFn: () => apiRequest<ModelItem[]>("/models"),
  });

  const { data: jobs } = useQuery({
    queryKey: ["training-jobs"],
    queryFn: () => apiRequest<JobItem[]>("/training"),
    refetchInterval: 4000,
  });

  const tabularModels = (models || []).filter((m) =>
    ["logistic_regression", "gradient_boosting", "standalone_kan", "haka"].includes(m.model_type)
  );

  const chartData = tabularModels.map((m) => ({
    name: `${m.name} v${m.version}`,
    Accuracy: m.metrics?.accuracy ?? 0,
    MacroF1: m.metrics?.macro_f1 ?? 0,
    WeightedF1: m.metrics?.weighted_f1 ?? 0,
  }));

  const handleStartTraining = async (e: React.FormEvent) => {
    e.preventDefault();
    const targetDs = datasetId || datasets?.[0]?.id;
    if (!targetDs) return;
    setErr(null);
    try {
      await apiRequest("/training", {
        method: "POST",
        body: JSON.stringify({
          dataset_id: targetDs,
          model_types: ["logistic_regression", "gradient_boosting", "standalone_kan", "haka"],
          epochs,
          learning_rate: lr,
        }),
      });
      await qc.invalidateQueries({ queryKey: ["training-jobs"] });
    } catch (error) {
      setErr(error instanceof ApiError ? error.message : "Failed to start training");
    }
  };

  const handleCancel = async (id: string) => {
    await apiRequest(`/training/${id}/cancel`, { method: "POST" });
    await qc.invalidateQueries({ queryKey: ["training-jobs"] });
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Training, Registry &amp; Evaluation"
        subtitle="Compare Logistic Regression, HistGradientBoosting, Standalone KAN, and HAKA on the held-out test split."
      />

      {err && <ErrorAlert message={err} />}

      {(user?.role === "ADMIN" || user?.role === "ANALYST") && datasets && datasets.length > 0 && (
        <form onSubmit={handleStartTraining} className="grid gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 sm:grid-cols-4">
          <select
            value={datasetId || datasets[0].id}
            onChange={(e) => setDatasetId(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>{d.name}</option>
            ))}
          </select>
          <input
            type="number"
            min={3}
            max={50}
            value={epochs}
            onChange={(e) => setEpochs(Number(e.target.value))}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
            aria-label="Epochs"
          />
          <input
            type="number"
            step="0.0005"
            min={0.0001}
            max={0.05}
            value={lr}
            onChange={(e) => setLr(Number(e.target.value))}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
            aria-label="Learning Rate"
          />
          <button
            type="submit"
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-teal-600 px-3 py-2 text-xs font-semibold text-white hover:bg-teal-500"
          >
            <Play className="h-3.5 w-3.5" /> Train All 4 Models
          </button>
        </form>
      )}

      {isLoading ? (
        <LoadingSkeleton rows={4} />
      ) : tabularModels.length === 0 ? (
        <EmptyState title="No trained models yet" description="Start a training job above to evaluate all 4 tabular models." />
      ) : (
        <>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-4 text-sm font-semibold text-slate-200">Test Set Benchmark Comparison</h2>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                  <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b", color: "#f1f5f9" }} />
                  <Legend />
                  <Bar dataKey="Accuracy" fill="#38bdf8" />
                  <Bar dataKey="MacroF1" fill="#14b8a6" />
                  <Bar dataKey="WeightedF1" fill="#f59e0b" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="px-4 py-3">Model</th>
                  <th className="px-4 py-3">Version</th>
                  <th className="px-4 py-3">Accuracy</th>
                  <th className="px-4 py-3">Macro-F1</th>
                  <th className="px-4 py-3">Weighted-F1</th>
                  <th className="px-4 py-3">Test Samples</th>
                  <th className="px-4 py-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {models?.map((m) => (
                  <tr key={m.id}>
                    <td className="px-4 py-3 font-medium text-slate-100">
                      <div>{m.name}</div>
                      <div className="text-[11px] text-slate-400">{m.architecture}</div>
                    </td>
                    <td className="px-4 py-3 text-slate-300">v{m.version}</td>
                    <td className="px-4 py-3 text-slate-200">{m.metrics?.accuracy?.toFixed(4) ?? "N/A"}</td>
                    <td className="px-4 py-3 font-semibold text-teal-300">{m.metrics?.macro_f1?.toFixed(4) ?? "N/A"}</td>
                    <td className="px-4 py-3 text-slate-200">{m.metrics?.weighted_f1?.toFixed(4) ?? "N/A"}</td>
                    <td className="px-4 py-3 text-slate-400">{m.metrics?.test_samples ?? "N/A"}</td>
                    <td className="px-4 py-3"><StatusBadge status={m.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {jobs && jobs.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h2 className="mb-3 text-sm font-semibold text-slate-200">Recent Training Jobs</h2>
          <div className="space-y-2">
            {jobs.slice(0, 5).map((j) => (
              <div key={j.id} className="flex items-center justify-between rounded-lg border border-slate-800 px-3 py-2 text-xs">
                <div>
                  <span className="font-medium text-slate-200">{j.model_type}</span>
                  <span className="ml-2 text-slate-400">({Math.round(j.progress * 100)}%)</span>
                </div>
                <div className="flex items-center gap-2">
                  <StatusBadge status={j.status} />
                  {(j.status === "RUNNING" || j.status === "QUEUED") && (
                    <button
                      type="button"
                      onClick={() => handleCancel(j.id)}
                      className="inline-flex items-center gap-1 rounded border border-rose-500/30 px-2 py-0.5 text-[11px] text-rose-300"
                    >
                      <Square className="h-3 w-3" /> Cancel
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
