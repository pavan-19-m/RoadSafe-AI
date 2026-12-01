import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";
import { apiRequest } from "../lib/api";
import { useAuth } from "../lib/auth";
import { ErrorAlert, LoadingSkeleton, PageHeader } from "../components/UiPrimitives";

interface GlobalShapRes {
  model_name: string;
  explainer: string;
  samples_evaluated: number;
  global_importance: Array<{ feature: string; mean_abs_shap: number; importance_pct: number }>;
  disclaimer: string;
}

export function ExplainabilityPage() {
  const { user } = useAuth();
  const [modelType, setModelType] = useState("gradient_boosting");

  const { data, isLoading, error } = useQuery({
    queryKey: ["global-shap", modelType],
    queryFn: () =>
      apiRequest<GlobalShapRes>("/explanations/shap", {
        method: "POST",
        body: JSON.stringify({ model_type: modelType }),
      }),
    enabled: user?.role === "ADMIN" || user?.role === "ANALYST",
  });

  return (
    <div className="space-y-6">
      <PageHeader
        title="SHAP Global Explainability"
        subtitle="Mean |SHAP| feature importance computed from registered tabular models."
        actions={
          <select
            value={modelType}
            onChange={(e) => setModelType(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100"
          >
            <option value="logistic_regression">Logistic Regression (LinearExplainer)</option>
            <option value="gradient_boosting">Gradient Boosting (Tree/KernelExplainer)</option>
            <option value="standalone_kan">Standalone KAN (KernelExplainer)</option>
            <option value="haka">Proposed HAKA (KernelExplainer)</option>
          </select>
        }
      />

      {user?.role === "VIEWER" ? (
        <ErrorAlert message="VIEWER accounts cannot trigger live SHAP computations. Sign in as ANALYST or ADMIN." />
      ) : isLoading ? (
        <LoadingSkeleton rows={5} />
      ) : error ? (
        <ErrorAlert message={(error as Error).message} />
      ) : data ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="mb-4 flex items-center justify-between text-xs text-slate-400">
            <span>Model: <strong className="text-slate-200">{data.model_name}</strong></span>
            <span>Explainer: <strong className="text-teal-300">{data.explainer}</strong> ({data.samples_evaluated} samples)</span>
          </div>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.global_importance} layout="vertical">
                <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                <YAxis type="category" dataKey="feature" width={200} stroke="#94a3b8" fontSize={10} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b", color: "#f1f5f9" }} />
                <Bar dataKey="importance_pct" fill="#14b8a6" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-3 text-xs text-slate-400">{data.disclaimer}</p>
        </div>
      ) : null}
    </div>
  );
}
