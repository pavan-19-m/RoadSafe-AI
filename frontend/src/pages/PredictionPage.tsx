import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { BatchPrediction } from "../components/BatchPrediction";
import { apiRequest, ApiError } from "../lib/api";
import { ErrorAlert, PageHeader } from "../components/UiPrimitives";
import { ShapReasoningData, ShapReasoningReport } from "../components/ShapReasoningReport";

interface PredictionResult {
  prediction_id: string;
  model_name: string;
  predicted_severity: string;
  probabilities: Record<string, number>;
  reasoning_report?: ShapReasoningData;
}

export function PredictionPage() {
  const [selection, setSelection] = useState("");
  const [mode, setMode] = useState("single");
  const [features, setFeatures] = useState<Record<string, string>>({});
  const { data: models } = useQuery({
    queryKey: ["prediction-versions"],
    queryFn: () => apiRequest<Array<{ id: string; name: string; version: number; model_type: string; status: string }>>("/models"),
  });
  const tabular = models?.filter((model) => ["haka", "standalone_kan", "gradient_boosting", "logistic_regression", "majority", "random_forest"].includes(model.model_type));
  const modelId = selection || tabular?.find((model) => model.model_type === "haka" && model.status === "ACTIVE")?.id || "";
  const { data: schema, error: schemaError } = useQuery({
    queryKey: ["prediction-schema", modelId],
    queryFn: () => apiRequest<{ features: Array<{ name: string; type: string; categories: string[]; required: boolean; unit?: string }> }>(`/predictions/schema/${modelId}`),
    enabled: Boolean(modelId),
  });
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    setLoading(true);
    try {
      const res = await apiRequest<PredictionResult>("/predictions", {
        method: "POST",
        body: JSON.stringify({
          model_id: modelId,
          include_shap: true,
          features,
        }),
      });
      setResult(res);
    } catch (error) {
      setErr(error instanceof ApiError ? error.message : "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Accident Severity Prediction &amp; Human-Readable SHAP Reasoning"
        subtitle="Classify accident conditions into Minor, Serious, or Fatal with a natural-language SHAP explanation report."
      />

      {err && <ErrorAlert message={err} />}

      <div className="flex flex-wrap gap-3">
        <label>Model version <select className="bg-slate-950 p-2" value={modelId}
          onChange={(e) => { setSelection(e.target.value); setFeatures({}); setResult(null); }}>
          <option value="">Select a model version</option>
          {tabular?.map((model) => <option key={model.id} value={model.id}>{model.name} v{model.version} ({model.status})</option>)}
        </select></label>
        <label>Mode <select className="bg-slate-950 p-2" value={mode} onChange={(e) => setMode(e.target.value)}>
          <option value="single">Single Prediction</option><option value="batch">Batch CSV Prediction</option>
        </select></label>
      </div>
      {schemaError && <ErrorAlert message={schemaError.message} />}
      {mode === "batch" ? <BatchPrediction key={modelId} modelId={modelId} /> : <div className="grid gap-6 lg:grid-cols-12">
        <form onSubmit={handleSubmit} className="rs-card space-y-4 p-4 lg:col-span-5">
          <div className="grid gap-3 sm:grid-cols-2">
            {schema?.features.map((field) => {
              const input = {
                value: features[field.name] || "",
                onChange: (event: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
                  setFeatures({ ...features, [field.name]: event.target.value }),
                required: field.required,
                className: "w-full rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-2",
              };
              return <label key={field.name} className="text-xs">{field.name.replaceAll("_", " ")} {field.unit && `(${field.unit})`}
                {field.categories.length ? <select {...input}><option value="">Select a value</option>
                  {field.categories.map((category) => <option key={category}>{category}</option>)}
                </select> : <input {...input} type={field.type === "number" ? "number" : "text"} step="any" />}
              </label>;
            })}
          </div>
          <button
            type="submit"
            disabled={loading || !schema}
            className="rs-btn-primary w-full py-2.5 text-xs disabled:opacity-50"
          >
            {loading ? "Generating Severity & Reasoning Report..." : "Predict Severity & Explain"}
          </button>
        </form>

        <div className="lg:col-span-7">
          {!result?.reasoning_report ? (
            <div className="rs-card py-20 text-center text-xs text-[#A7B1BA]">
              Submit accident conditions to generate the 8-section human-readable SHAP Accident Reasoning Report.
            </div>
          ) : (
            <ShapReasoningReport report={result.reasoning_report} />
          )}
        </div>
      </div>}
    </div>
  );
}
