import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend } from "recharts";
import { apiRequest } from "../lib/api";
import { useAuth } from "../lib/auth";
import { EmptyState, ErrorAlert, LoadingSkeleton, PageHeader, StatusBadge } from "../components/UiPrimitives";

interface ModelItem {
  id: string;
  name: string;
  model_type: string;
  architecture: string;
  version: number;
  status: string;
  created_at: string;
  training_duration_sec?: number;
  training_job_id?: string;
  configuration?: { datasets?: Array<{ name: string; source_kind: string }> };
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

export function ModelsPage({ mode = "comparison" }: { mode?: "comparison" | "registry" }) {
  const { user } = useAuth();
  const qc = useQueryClient();
  const [comparison, setComparison] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const { data: models, isLoading } = useQuery({
    queryKey: ["models"],
    queryFn: () => apiRequest<ModelItem[]>("/models"),
  });
  const tabularModels = (models || []).filter((m) =>
    ["logistic_regression", "gradient_boosting", "standalone_kan", "haka", "majority", "random_forest", "haka_no_autoencoder", "haka_no_attention", "haka_no_kan"].includes(m.model_type)
  );

  const comparisons = Array.from(new Set(tabularModels.map((model) => model.training_job_id).filter(Boolean)));
  const comparisonId = comparison || comparisons[0];
  const chartData = tabularModels.filter((model) => comparisonId && model.training_job_id === comparisonId).map((m) => ({
    name: `${m.name} v${m.version}`,
    Accuracy: m.metrics?.accuracy,
    MacroF1: m.metrics?.macro_f1,
    WeightedF1: m.metrics?.weighted_f1,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title={mode === "registry" ? "Model Registry" : "Model Comparison"}
        subtitle={mode === "registry" ? "Inspect checkpoints and activate a version. Activate an earlier version to roll back." : "Compare versions evaluated on the same testing records."}
      />

      {err && <ErrorAlert message={err} />}

      {isLoading ? (
        <LoadingSkeleton rows={4} />
      ) : !models?.length ? (
        <EmptyState title="No trained models yet" description="Start a training job to evaluate the tabular models together." />
      ) : (
        <>
          {mode === "comparison" && <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-4 text-sm font-semibold text-slate-200">Test Set Benchmark Comparison</h2>
            <label>Benchmark run <select className="bg-slate-950 p-2" value={comparisonId ?? ""} onChange={(e) => setComparison(e.target.value)}>
              {comparisons.map((id) => <option key={id} value={id}>{id}</option>)}
            </select></label>
            {!chartData.length && <p>Run a common-split benchmark to compare model versions here.</p>}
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
          </div>}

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
                {(mode === "registry" ? models : tabularModels.filter((model) => model.training_job_id === comparisonId || !comparisonId)).map((m) => (
                  <tr key={m.id}>
                    <td className="px-4 py-3 font-medium text-slate-100">
                      <div>{m.name}</div>
                      <div className="text-[11px] text-slate-400">{m.architecture}</div>
                      {mode === "registry" && <p className="text-[11px] text-slate-400">{new Date(m.created_at).toLocaleDateString()}
                        {m.training_job_id && <> · <a className="underline" href="/experiments">Experiment {m.training_job_id.slice(0, 8)}</a></>}
                      </p>}
                      {m.configuration?.datasets?.length ? <div className="text-[11px] text-slate-400">
                        {m.configuration.datasets.map((dataset) => `${dataset.name} (${dataset.source_kind})`).join(", ")}
                      </div> : null}
                      {m.metrics && <details><summary>Evaluation details</summary>
                        <pre className="max-h-48 max-w-xs overflow-auto">{JSON.stringify(m.metrics, null, 2)}</pre>
                      </details>}
                    </td>
                    <td className="px-4 py-3 text-slate-300">v{m.version}</td>
                    <td className="px-4 py-3 text-slate-200">{m.metrics?.accuracy?.toFixed(4) ?? "N/A"}</td>
                    <td className="px-4 py-3 font-semibold text-teal-300">{m.metrics?.macro_f1?.toFixed(4) ?? "N/A"}</td>
                    <td className="px-4 py-3 text-slate-200">{m.metrics?.weighted_f1?.toFixed(4) ?? "N/A"}</td>
                    <td className="px-4 py-3 text-slate-400">{m.metrics?.test_samples ?? "N/A"}</td>
                    <td className="px-4 py-3"><StatusBadge status={m.status} />
                      {mode === "registry" && <ArtifactCheck id={m.id} />}
                      {mode === "registry" && user?.role === "ADMIN" && m.status === "INACTIVE" && <button className="ml-2 underline" onClick={async () => {
                        try {
                          await apiRequest(`/models/${m.id}/status?status_value=ACTIVE`, { method: "PATCH" });
                          await qc.invalidateQueries({ queryKey: ["models"] });
                        } catch (error) {
                          setErr(error instanceof Error ? error.message : "Activation failed");
                        }
                      }}>Activate</button>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

    </div>
  );
}

function ArtifactCheck({ id }: { id: string }) {
  const [message, setMessage] = useState("");
  const [details, setDetails] = useState<object>();
  return <div><button className="underline" onClick={async () => {
    setMessage("Checking checkpoint…");
    try {
      const result = await apiRequest<{ compatible: boolean; detail: string }>(`/models/${id}/verify`);
      setMessage(result.detail);
      setDetails(result.compatible ? result : undefined);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Checkpoint check failed");
    }
  }}>Verify checkpoint</button><p role="status">{message}</p>{details && <details><summary>Checkpoint details</summary><pre className="max-h-52 max-w-sm overflow-auto">{JSON.stringify(details, null, 2)}</pre></details>}</div>;
}
