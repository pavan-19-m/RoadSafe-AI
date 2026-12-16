import { useQuery } from "@tanstack/react-query";
import React, { useState } from "react";
import { Sliders, ArrowRightLeft } from "lucide-react";
import { apiRequest, ApiError } from "../lib/api";
import { ErrorAlert, PageHeader, StatusBadge } from "../components/UiPrimitives";

interface SimResult {
  predicted_severity: string;
  probabilities: Record<string, number>;
  model_name: string;
}

const DEFAULT_FEATURES = {
  hour: 18,
  day_of_week: "Friday",
  weather_conditions: "Normal",
  light_conditions: "Daylight",
  road_surface_conditions: "Dry",
  types_of_junction: "Y Shape",
  number_of_vehicles_involved: 2,
  type_of_vehicle: "Automobile",
  driving_experience: "2-5yr",
};

export function SimulatorPage() {
  const [modelType, setModelType] = useState("haka");
  const [baseline, setBaseline] = useState<Record<string, string>>({});
  const [scenario, setScenario] = useState<Record<string, string>>({});
  const { data: models, error: modelsError } = useQuery({
    queryKey: ["simulator-models"],
    queryFn: () => apiRequest<Array<{ id: string; model_type: string; version: number; name: string }>>("/models?status=ACTIVE"),
  });
  const model = models?.filter((item) => item.model_type === modelType).sort((a, b) => b.version - a.version)[0];
  const { data: schema, error: schemaError } = useQuery({
    queryKey: ["simulator-schema", model?.id],
    enabled: Boolean(model),
    queryFn: () => apiRequest<{ features: Array<{ name: string; type: string; categories: string[]; required: boolean }> }>(`/predictions/schema/${model?.id}`),
  });
  const defaults: Record<string, string | number> = DEFAULT_FEATURES;
  const defaultValue = (field: NonNullable<typeof schema>["features"][number]) => {
    const value = defaults[field.name];
    return value != null && (!field.categories.length || field.categories.includes(String(value))) ? String(value) : "";
  };
  function scenarioInputs(edits: Record<string, string>) {
    return Object.fromEntries((schema?.features || []).flatMap((field) => {
      const value = edits[field.name] ?? defaultValue(field);
      return value === "" ? [] : [[field.name, field.type === "number" ? Number(value) : value]];
    }));
  }
  const [baseRes, setBaseRes] = useState<SimResult | null>(null);
  const [scenRes, setScenRes] = useState<SimResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const runComparison = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!model || !schema) return;
    setLoading(true);
    setBaseRes(null);
    setScenRes(null);
    setErr(null);
    try {
      const [r1, r2] = await Promise.all([
        apiRequest<SimResult>("/predictions", {
          method: "POST",
          body: JSON.stringify({ model_id: model.id, features: scenarioInputs(baseline), include_shap: false }),
        }),
        apiRequest<SimResult>("/predictions", {
          method: "POST",
          body: JSON.stringify({ model_id: model.id, features: scenarioInputs({ ...baseline, ...scenario }), include_shap: false }),
        }),
      ]);
      setBaseRes(r1);
      setScenRes(r2);
    } catch (error) {
      setErr(error instanceof ApiError ? error.message : "Simulation failed");
    } finally {
      setLoading(false);
    }
  };

  const renderForm = (
    title: string,
    values: Record<string, string>,
    onChange: (next: Record<string, string>) => void
  ) => (
    <div className="rs-card space-y-3 p-4">
      <h2 className="text-sm font-semibold text-[#F2F4F5]">{title}</h2>
      <div className="grid gap-3 sm:grid-cols-2">
        {schema?.features.map((field) => {
          const value = values[field.name] ?? defaultValue(field);
          const classes = "mt-1 w-full rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1.5 text-xs text-[#F2F4F5]";
          const change = (next: string) => onChange({ ...values, [field.name]: next });
          return <label key={field.name} className="text-xs text-[#A7B1BA]">
            {field.name.replaceAll("_", " ")}
            {field.categories.length ? <select className={classes} required={field.required} value={value}
              onChange={(e) => change(e.target.value)}>
              <option value="">Use model imputation</option>
              {field.categories.map((category) => <option key={category}>{category}</option>)}
            </select> : <input className={classes} type={field.type === "number" ? "number" : "text"}
              step="any" min={field.name === "hour" ? 0 : undefined} max={field.name === "hour" ? 23 : undefined}
              required={field.required} value={value} placeholder="Use model imputation"
              onChange={(e) => change(e.target.value)} />}
          </label>;
        })}
      </div>
    </div>
  );

  return (
    <div className="space-y-6">
      <PageHeader
        title="Counterfactual What-If Simulator"
        subtitle="Compare real trained-model class probabilities across baseline and modified road/environmental scenarios."
      />

      {(err || modelsError || schemaError) && <ErrorAlert message={err || modelsError?.message || schemaError?.message || ""} />}

      <form onSubmit={runComparison} className="space-y-4">
        <div className="rs-card flex flex-wrap items-center justify-between gap-3 p-4">
          <div className="flex items-center gap-2 text-xs text-[#A7B1BA]">
            <Sliders className="h-4 w-4 text-[#E04F45]" />
            <span>Active Model:</span>
            <select
              value={modelType}
              onChange={(e) => { setModelType(e.target.value); setBaseline({}); setScenario({}); setBaseRes(null); setScenRes(null); }}
              className="rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1.5 text-xs text-[#F2F4F5]"
            >
              <option value="haka">Proposed HAKA</option>
              <option value="standalone_kan">Standalone KAN</option>
              <option value="gradient_boosting">Gradient Boosting</option>
              <option value="logistic_regression">Logistic Regression</option>
            </select>
            {model && <span>v{model.version}</span>}
          </div>
          <button
            type="submit"
            disabled={loading || !schema}
            className="rs-btn-primary inline-flex items-center gap-2 px-4 py-2 text-xs disabled:opacity-60"
          >
            <ArrowRightLeft className="h-3.5 w-3.5" />
            {loading ? "Running Inference..." : "Compare Baseline vs Scenario"}
          </button>
        </div>

        <p className="text-xs text-[#A7B1BA]">Scenario B starts with the baseline values. Blank optional fields use the fitted model’s imputation.</p>
        <div className="grid gap-4 lg:grid-cols-2">
          {renderForm("Baseline Scenario (A)", baseline, setBaseline)}
          {renderForm("Counterfactual Scenario (B)", { ...baseline, ...scenario }, (values) => setScenario(
            Object.fromEntries(Object.entries(values).filter(([name, value]) => value !== (baseline[name] ??
              defaultValue(schema!.features.find((field) => field.name === name)!))))
          ))}
        </div>
      </form>

      {baseRes && scenRes && (
        <div className="grid gap-4 lg:grid-cols-2">
          {[
            { label: "Baseline (A)", res: baseRes },
            { label: "Counterfactual (B)", res: scenRes },
          ].map(({ label, res }) => (
            <div key={label} className="rs-card space-y-3 p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-[#F2F4F5]">{label}</span>
                <StatusBadge status={res.predicted_severity} />
              </div>
              <div className="space-y-2">
                {Object.entries(res.probabilities).map(([cls, p]) => (
                  <div key={cls}>
                    <div className="flex justify-between text-xs">
                      <span className="text-[#A7B1BA]">{cls}</span>
                      <span className="font-mono text-[#F2F4F5]">{(p * 100).toFixed(1)}%{res === scenRes && ` (${((p - (baseRes.probabilities[cls] ?? 0)) * 100).toFixed(2)} pp vs A)`}</span>
                    </div>
                    <div className="mt-1 h-2 overflow-hidden rounded bg-[#101820]">
                      <div className="h-full bg-[#E04F45]" style={{ width: `${Math.min(100, p * 100)}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
      {baseRes && scenRes && (
        <p className="text-xs text-[#A7B1BA]">
          This comparison measures model sensitivity to input changes. Establishing real-world causal effects requires separate evidence.
        </p>
      )}
    </div>
  );
}
