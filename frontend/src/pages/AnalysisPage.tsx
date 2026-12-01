import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend } from "recharts";
import { apiRequest } from "../lib/api";
import { EmptyState, ErrorAlert, LoadingSkeleton, PageHeader } from "../components/UiPrimitives";

interface DatasetSummary {
  id: string;
  name: string;
}

interface EdaResponse {
  dataset_id: string;
  dataset_name: string;
  total_records: number;
  severity_distribution: Array<{ severity: string; count: number; percentage: number }>;
  missing_values: Array<{ column: string; missing_count: number; missing_pct: number }>;
  cross_tabulations: Record<string, Array<{ category: string; Minor: number; Serious: number; Fatal: number; total: number }>>;
  disclaimer: string;
}

export function AnalysisPage() {
  const { data: datasets } = useQuery({
    queryKey: ["datasets"],
    queryFn: () => apiRequest<DatasetSummary[]>("/datasets"),
  });
  const [selectedDs, setSelectedDs] = useState<string>("");
  const dsId = selectedDs || datasets?.[0]?.id || "";
  const [dim, setDim] = useState<string>("weather_conditions");

  const { data: eda, isLoading, error } = useQuery({
    queryKey: ["eda", dsId],
    queryFn: () => apiRequest<EdaResponse>(`/datasets/${dsId}/analysis`),
    enabled: !!dsId,
  });

  if (!datasets || datasets.length === 0) {
    return (
      <div>
        <PageHeader title="Exploratory Data Analysis" />
        <EmptyState title="No datasets available" description="Upload a dataset first to inspect exploratory distributions." />
      </div>
    );
  }

  const availableDims = eda ? Object.keys(eda.cross_tabulations) : [];
  const activeDim = availableDims.includes(dim) ? dim : availableDims[0];
  const ctData = activeDim && eda ? eda.cross_tabulations[activeDim] : [];

  return (
    <div>
      <PageHeader
        title="Exploratory Data Analysis"
        subtitle="Real distributions, missing-value profiles, and severity cross-tabulations."
        actions={
          <select
            value={dsId}
            onChange={(e) => setSelectedDs(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100"
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>{d.name}</option>
            ))}
          </select>
        }
      />

      {isLoading ? (
        <LoadingSkeleton rows={5} />
      ) : error ? (
        <ErrorAlert message={(error as Error).message} />
      ) : eda ? (
        <div className="space-y-6">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-200">
                Severity Cross-Tabulation by Feature ({eda.total_records.toLocaleString()} records)
              </h2>
              <select
                value={activeDim || ""}
                onChange={(e) => setDim(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-200"
              >
                {availableDims.map((k) => (
                  <option key={k} value={k}>{k}</option>
                ))}
              </select>
            </div>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ctData}>
                  <XAxis dataKey="category" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b", color: "#f1f5f9" }} />
                  <Legend />
                  <Bar dataKey="Minor" stackId="a" fill="#10b981" />
                  <Bar dataKey="Serious" stackId="a" fill="#f59e0b" />
                  <Bar dataKey="Fatal" stackId="a" fill="#f43f5e" />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-3 text-[11px] text-slate-400">{eda.disclaimer}</p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-3 text-sm font-semibold text-slate-200">Missing Values Profile</h2>
            {eda.missing_values.length === 0 ? (
              <div className="text-xs text-slate-400">No missing values detected in this dataset.</div>
            ) : (
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={eda.missing_values}>
                    <XAxis dataKey="column" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={11} />
                    <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b", color: "#f1f5f9" }} />
                    <Bar dataKey="missing_count" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </div>
      ) : null}
    </div>
  );
}
