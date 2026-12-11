import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from "recharts";
import { Activity, Camera, Database, Layers } from "lucide-react";
import { apiRequest } from "../lib/api";
import { EmptyState, ErrorAlert, LoadingSkeleton, PageHeader, StatCard, StatusBadge } from "../components/UiPrimitives";

interface DashboardSummary {
  total_datasets: number;
  total_accident_records: number;
  trained_models_count: number;
  image_analyses_count: number;
  best_verified_model: {
    id: string;
    name: string;
    model_type: string;
    version: number;
    macro_f1: number;
    accuracy: number;
  } | null;
  latest_training_job: {
    id: string;
    model_type: string;
    status: string;
    progress: number;
  } | null;
  severity_distribution: Record<string, number>;
  latest_dataset: {
    id: string;
    name: string;
    row_count: number;
    is_synthetic: boolean;
  } | null;
  recent_predictions: Array<{
    id: string;
    model_name: string;
    predicted_class: string;
    created_at: string;
  }>;
}

const COLORS: Record<string, string> = {
  Minor: "#10b981",
  Serious: "#f59e0b",
  Fatal: "#f43f5e",
};

export function DashboardPage() {
  const { data, isLoading, error } = useQuery({
    queryKey: ["dashboard-summary"],
    queryFn: () => apiRequest<DashboardSummary>("/dashboard/summary"),
  });

  if (isLoading) return <LoadingSkeleton rows={5} />;
  if (error) return <ErrorAlert message={(error as Error).message} />;
  if (!data) return null;

  const sevData = Object.entries(data.severity_distribution).map(([name, count]) => ({
    name,
    count,
  }));

  return (
    <div>
      <PageHeader
        title="Research Overview Dashboard"
        subtitle="Live metrics derived directly from registered datasets, trained models, and database records."
      />

      {data.total_datasets === 0 ? (
        <EmptyState
          title="No datasets uploaded yet"
          description="Upload a verified road accident CSV dataset to begin exploratory analysis and model training."
          action={
            <Link to="/datasets" className="rounded-lg bg-teal-600 px-4 py-2 text-xs font-semibold text-white hover:bg-teal-500">
              Go to Datasets
            </Link>
          }
        />
      ) : (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatCard
              label="Total Accident Records"
              value={data.total_accident_records.toLocaleString()}
              hint={`${data.total_datasets} registered dataset(s)`}
              icon={<Database className="h-4 w-4" />}
            />
            <StatCard
              label="Active Trained Models"
              value={data.trained_models_count}
              hint={data.best_verified_model ? `Primary: ${data.best_verified_model.name}` : "No trained models yet"}
              icon={<Layers className="h-4 w-4" />}
            />
            <StatCard
              label="Active HAKA Macro-F1"
              value={
                data.best_verified_model?.macro_f1 != null
                  ? data.best_verified_model.macro_f1.toFixed(4)
                  : "No models"
              }
              hint={
                data.best_verified_model?.accuracy != null
                  ? `Test Accuracy: ${(data.best_verified_model.accuracy * 100).toFixed(2)}%`
                  : "Train models to evaluate"
              }
              icon={<Activity className="h-4 w-4" />}
            />
            <StatCard
              label="Image Grad-CAM Analyses"
              value={data.image_analyses_count}
              hint="Road surface hazard CNN"
              icon={<Camera className="h-4 w-4" />}
            />
          </div>

          <div className="mt-6 grid gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-200">
                  Severity Distribution ({data.latest_dataset?.name})
                </h2>
                {data.latest_dataset?.is_synthetic && <StatusBadge status="SYNTHETIC" />}
              </div>
              {sevData.length > 0 ? (
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={sevData}>
                      <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                      <YAxis stroke="#94a3b8" fontSize={12} />
                      <Tooltip
                        contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b", color: "#f1f5f9" }}
                      />
                      <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                        {sevData.map((entry) => (
                          <Cell key={entry.name} fill={COLORS[entry.name] || "#14b8a6"} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="py-12 text-center text-xs text-slate-500">No severity counts available.</div>
              )}
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <h2 className="mb-4 text-sm font-semibold text-slate-200">Recent Training &amp; Predictions</h2>
              {data.latest_training_job ? (
                <div className="mb-4 flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                  <div>
                    <div className="text-xs font-medium text-slate-200">
                      Latest Training Job: {data.latest_training_job.model_type}
                    </div>
                    <div className="text-[11px] text-slate-400">
                      Progress: {Math.round(data.latest_training_job.progress * 100)}%
                    </div>
                  </div>
                  <StatusBadge status={data.latest_training_job.status} />
                </div>
              ) : (
                <div className="mb-4 text-xs text-slate-500">No training jobs recorded yet.</div>
              )}

              <div className="space-y-2">
                {data.recent_predictions.length === 0 ? (
                  <div className="text-xs text-slate-500">No predictions recorded yet.</div>
                ) : (
                  data.recent_predictions.map((p) => (
                    <div
                      key={p.id}
                      className="flex items-center justify-between rounded-lg border border-slate-800/80 px-3 py-2 text-xs"
                    >
                      <span className="text-slate-300">{p.model_name}</span>
                      <StatusBadge status={p.predicted_class} />
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
