import { BatchPrediction } from "../components/BatchPrediction";
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiRequest } from "../lib/api";
import { useAuth } from "../lib/auth";
import { ErrorAlert, LoadingSkeleton, PageHeader } from "../components/UiPrimitives";
import { ShapReasoningData, ShapReasoningReport } from "../components/ShapReasoningReport";

interface GlobalShapRes {
  model_name: string;
  explainer: string;
  samples_evaluated: number;
  model_version: number;
  output_space: string;
  class_importance: Record<string, Array<{ feature: string; mean_abs_shap: number; signed_samples: number[] }>>;
  reasoning_report: ShapReasoningData;
}

export function ExplainabilityPage() {
  const { user } = useAuth();
  const [tab, setTab] = useState("global");
  const [modelId, setModelId] = useState("");
  const [predictionId, setPredictionId] = useState("");
  const { data: models } = useQuery({ queryKey: ["models"], queryFn: () => apiRequest<Array<{
    id: string; name: string; version: number; model_type: string; status: string;
  }>>("/models") });
  const { data: previous } = useQuery({ queryKey: ["shap-saved-rows"], enabled: tab === "local",
    queryFn: () => apiRequest<Array<{ id: string; model_name: string; predicted_class: string }>>("/predictions") });
  const { data: saved, error: savedError } = useQuery({
    queryKey: ["shap-saved-row", predictionId], enabled: tab === "local" && !!predictionId,
    queryFn: () => apiRequest<{ reasoning_report?: ShapReasoningData; explanation: Record<string, unknown>;
      predicted_class: string; probabilities: Record<string, number> }>(`/explanations/${predictionId}`),
  });
  const tabular = models?.filter((model) => !model.model_type.includes("cnn") && !model.model_type.includes("resnet")) ?? [];
  const [modelType, setModelType] = useState("haka");

  const { data, isLoading, error } = useQuery({
    queryKey: ["global-shap", modelType, modelId],
    queryFn: () =>
      apiRequest<GlobalShapRes>("/explanations/shap", {
        method: "POST",
        body: JSON.stringify({ model_type: modelType, model_id: modelId || undefined }),
      }),
    enabled: tab === "global" && (user?.role === "ADMIN" || user?.role === "ANALYST"),
  });

  return (
    <div className="space-y-6">
      <PageHeader
        title="SHAP Global Accident Reasoning Report"
        subtitle="Human-readable global feature attribution derived from actual SHAP values across sampled records."
        actions={
          <select
            value={modelType}
            onChange={(e) => setModelType(e.target.value)}
            className="rounded-lg border border-[#253A4D] bg-[#172633] px-3 py-1.5 text-xs text-[#F2F4F5]"
          >
            <option value="haka">Proposed HAKA (KernelExplainer)</option>
            <option value="standalone_kan">Standalone KAN (KernelExplainer)</option>
            <option value="gradient_boosting">Gradient Boosting (Tree/KernelExplainer)</option>
            <option value="logistic_regression">Logistic Regression (LinearExplainer)</option>
          </select>
        }
      />

      <nav aria-label="SHAP views" className="flex gap-3">{["global", "local", "batch"].map((item) =>
        <button key={item} className="rs-btn-primary px-3 py-1 capitalize" aria-pressed={tab === item} onClick={() => setTab(item)}>{item}</button>)}</nav>
      {tab !== "local" && <label>Model version <select className="bg-slate-950 p-2" value={modelId} onChange={(e) => setModelId(e.target.value)}>
        <option value="">Use active model type</option>
        {tabular.map((model) => <option value={model.id} key={model.id}>{model.name} v{model.version} · {model.status}</option>)}
      </select></label>}
      {tab === "batch" && user?.role !== "VIEWER" && <BatchPrediction modelId={modelId || tabular.find((model) => model.model_type === modelType && model.status === "ACTIVE")?.id || ""} />}
      {tab === "local" && <section className="rs-card space-y-3 p-4">
        <label>Saved prediction <select className="bg-slate-950 p-2" value={predictionId} onChange={(e) => setPredictionId(e.target.value)}>
          <option value="">Select a prediction</option>{previous?.map((row) => <option key={row.id} value={row.id}>{row.model_name} · {row.predicted_class} · {row.id.slice(0, 8)}</option>)}
        </select></label>
        {savedError && <ErrorAlert message={savedError.message} />}
        {saved && <><p>{saved.predicted_class} · {Object.entries(saved.probabilities).map(([label, probability]) => `${label} ${(probability * 100).toFixed(1)}%`).join(" · ")}</p>
          {saved.reasoning_report?.A_predicted_severity && <ShapReasoningReport report={saved.reasoning_report} />}
          <details><summary>Stored SHAP and prediction inputs</summary><pre className="max-h-96 overflow-auto">{JSON.stringify(saved.explanation, null, 2)}</pre></details></>}
      </section>}
      {tab === "global" && data && <p>{data.model_name} v{data.model_version} · {data.samples_evaluated} sampled training-background records · {data.explainer}</p>}
      {tab === "global" && data && Object.entries(data.class_importance).map(([label, features]) =>
        <details className="rs-card p-3" key={label}><summary>{label} importance · {data.output_space}</summary>
          {features.map((feature) => <p key={feature.feature}>{feature.feature} · mean |SHAP| {feature.mean_abs_shap.toFixed(5)}
            <span className="ml-2 text-slate-400">Range {Math.min(...feature.signed_samples).toFixed(5)} to {Math.max(...feature.signed_samples).toFixed(5)}</span></p>)}
        </details>)}
      {tab === "global" && (user?.role === "VIEWER" ? (
        <ErrorAlert message="VIEWER accounts cannot trigger live SHAP computations. Sign in as ANALYST or ADMIN." />
      ) : isLoading ? (
        <LoadingSkeleton rows={5} />
      ) : error ? (
        <ErrorAlert message={(error as Error).message} />
      ) : data?.reasoning_report ? (
        <ShapReasoningReport report={data.reasoning_report} />
      ) : null)}
    </div>
  );
}
