import React, { useState } from "react";
import { Sliders, ArrowRightLeft, AlertTriangle } from "lucide-react";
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
  const [baseline, setBaseline] = useState({ ...DEFAULT_FEATURES });
  const [scenario, setScenario] = useState({ ...DEFAULT_FEATURES, hour: 22, weather_conditions: "Raining", light_conditions: "Darkness - lights lit" });
  const [baseRes, setBaseRes] = useState<SimResult | null>(null);
  const [scenRes, setScenRes] = useState<SimResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const runComparison = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setErr(null);
    try {
      const [r1, r2] = await Promise.all([
        apiRequest<SimResult>("/predictions", {
          method: "POST",
          body: JSON.stringify({ model_type: modelType, features: baseline, include_shap: false }),
        }),
        apiRequest<SimResult>("/predictions", {
          method: "POST",
          body: JSON.stringify({ model_type: modelType, features: scenario, include_shap: false }),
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
    values: typeof DEFAULT_FEATURES,
    onChange: (next: typeof DEFAULT_FEATURES) => void
  ) => (
    <div className="rs-card space-y-3 p-4">
      <h2 className="text-sm font-semibold text-[#F2F4F5]">{title}</h2>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="text-xs text-[#A7B1BA]">
          Hour (0–23)
          <input
            type="number"
            min={0}
            max={23}
            value={values.hour}
            onChange={(e) => onChange({ ...values, hour: Number(e.target.value) })}
            className="mt-1 w-full rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1.5 text-xs text-[#F2F4F5]"
          />
        </label>
        <label className="text-xs text-[#A7B1BA]">
          Vehicles Involved
          <input
            type="number"
            min={1}
            max={10}
            value={values.number_of_vehicles_involved}
            onChange={(e) => onChange({ ...values, number_of_vehicles_involved: Number(e.target.value) })}
            className="mt-1 w-full rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1.5 text-xs text-[#F2F4F5]"
          />
        </label>
        <label className="text-xs text-[#A7B1BA]">
          Weather
          <select
            value={values.weather_conditions}
            onChange={(e) => onChange({ ...values, weather_conditions: e.target.value })}
            className="mt-1 w-full rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1.5 text-xs text-[#F2F4F5]"
          >
            <option value="Normal">Normal</option>
            <option value="Raining">Raining</option>
            <option value="Fog or mist">Fog or mist</option>
            <option value="Windy">Windy</option>
          </select>
        </label>
        <label className="text-xs text-[#A7B1BA]">
          Lighting
          <select
            value={values.light_conditions}
            onChange={(e) => onChange({ ...values, light_conditions: e.target.value })}
            className="mt-1 w-full rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1.5 text-xs text-[#F2F4F5]"
          >
            <option value="Daylight">Daylight</option>
            <option value="Darkness - lights lit">Darkness - lights lit</option>
            <option value="Darkness - no lighting">Darkness - no lighting</option>
          </select>
        </label>
        <label className="text-xs text-[#A7B1BA]">
          Road Surface
          <select
            value={values.road_surface_conditions}
            onChange={(e) => onChange({ ...values, road_surface_conditions: e.target.value })}
            className="mt-1 w-full rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1.5 text-xs text-[#F2F4F5]"
          >
            <option value="Dry">Dry</option>
            <option value="Wet or damp">Wet or damp</option>
          </select>
        </label>
        <label className="text-xs text-[#A7B1BA]">
          Day of Week
          <select
            value={values.day_of_week}
            onChange={(e) => onChange({ ...values, day_of_week: e.target.value })}
            className="mt-1 w-full rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1.5 text-xs text-[#F2F4F5]"
          >
            {["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].map((d) => (
              <option key={d} value={d}>{d}</option>
            ))}
          </select>
        </label>
      </div>
    </div>
  );

  return (
    <div className="space-y-6">
      <PageHeader
        title="Counterfactual What-If Simulator"
        subtitle="Compare real trained-model class probabilities across baseline and modified road/environmental scenarios."
      />

      <div className="flex items-start gap-2.5 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
        <span>
          Counterfactual input changes measure statistical sensitivity of the trained model; they do{" "}
          <strong>not</strong> establish real-world causal effects on accident severity.
        </span>
      </div>

      {err && <ErrorAlert message={err} />}

      <form onSubmit={runComparison} className="space-y-4">
        <div className="rs-card flex flex-wrap items-center justify-between gap-3 p-4">
          <div className="flex items-center gap-2 text-xs text-[#A7B1BA]">
            <Sliders className="h-4 w-4 text-[#E04F45]" />
            <span>Active Model:</span>
            <select
              value={modelType}
              onChange={(e) => setModelType(e.target.value)}
              className="rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1.5 text-xs text-[#F2F4F5]"
            >
              <option value="haka">Proposed HAKA</option>
              <option value="standalone_kan">Standalone KAN</option>
              <option value="gradient_boosting">Gradient Boosting</option>
              <option value="logistic_regression">Logistic Regression</option>
            </select>
          </div>
          <button
            type="submit"
            disabled={loading}
            className="rs-btn-primary inline-flex items-center gap-2 px-4 py-2 text-xs disabled:opacity-60"
          >
            <ArrowRightLeft className="h-3.5 w-3.5" />
            {loading ? "Running Inference..." : "Compare Baseline vs Scenario"}
          </button>
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          {renderForm("Baseline Scenario (A)", baseline, setBaseline)}
          {renderForm("Counterfactual Scenario (B)", scenario, setScenario)}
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
                      <span className="font-mono text-[#F2F4F5]">{(p * 100).toFixed(1)}%</span>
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
    </div>
  );
}
