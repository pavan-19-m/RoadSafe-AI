import React, { useState } from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from "recharts";
import { apiRequest, ApiError } from "../lib/api";
import { ErrorAlert, PageHeader, StatusBadge } from "../components/UiPrimitives";

interface PredictionResult {
  prediction_id: string;
  model_name: string;
  predicted_severity: string;
  probabilities: Record<string, number>;
  explanation?: {
    explainer?: string;
    contributions?: Array<{ feature: string; shap_value: number; direction: string }>;
    disclaimer?: string;
  };
}

export function PredictionPage() {
  const [modelType, setModelType] = useState("haka");
  const [hour, setHour] = useState(22);
  const [dayOfWeek, setDayOfWeek] = useState("Friday");
  const [vehicles, setVehicles] = useState(2);
  const [weather, setWeather] = useState("Normal");
  const [light, setLight] = useState("Darkness - lights lit");
  const [junction, setJunction] = useState("No junction");
  const [surface, setSurface] = useState("Dry");
  const [collision, setCollision] = useState("Vehicle with vehicle collision");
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
          model_type: modelType,
          include_shap: true,
          features: {
            hour,
            day_of_week: dayOfWeek,
            number_of_vehicles_involved: vehicles,
            weather_conditions: weather,
            light_conditions: light,
            types_of_junction: junction,
            road_surface_conditions: surface,
            type_of_collision: collision,
          },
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
        title="Accident Severity Prediction &amp; Local SHAP"
        subtitle="Run inference using registered tabular models with live local SHAP feature attribution."
      />

      {err && <ErrorAlert message={err} />}

      <div className="grid gap-6 lg:grid-cols-2">
        <form onSubmit={handleSubmit} className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs text-slate-400">Model</label>
              <select value={modelType} onChange={(e) => setModelType(e.target.value)} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs">
                <option value="haka">Proposed HAKA</option>
                <option value="standalone_kan">Standalone KAN</option>
                <option value="gradient_boosting">Gradient Boosting (HistGBM)</option>
                <option value="logistic_regression">Logistic Regression</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">Hour of Day (0-23)</label>
              <input type="number" min={0} max={23} value={hour} onChange={(e) => setHour(Number(e.target.value))} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs" />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">Day of Week</label>
              <select value={dayOfWeek} onChange={(e) => setDayOfWeek(e.target.value)} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs">
                {["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].map((d) => (
                  <option key={d} value={d}>{d}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">Vehicles Involved</label>
              <input type="number" min={1} max={15} value={vehicles} onChange={(e) => setVehicles(Number(e.target.value))} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs" />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">Weather Conditions</label>
              <select value={weather} onChange={(e) => setWeather(e.target.value)} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs">
                <option value="Normal">Normal</option>
                <option value="Raining">Raining</option>
                <option value="Fog or mist">Fog or mist</option>
                <option value="Cloudy">Cloudy</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">Light Conditions</label>
              <select value={light} onChange={(e) => setLight(e.target.value)} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs">
                <option value="Daylight">Daylight</option>
                <option value="Darkness - lights lit">Darkness - lights lit</option>
                <option value="Darkness - no lighting">Darkness - no lighting</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">Junction Type</label>
              <select value={junction} onChange={(e) => setJunction(e.target.value)} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs">
                <option value="No junction">No junction</option>
                <option value="Y Shape">Y Shape</option>
                <option value="Crossing">Crossing</option>
                <option value="T Shape">T Shape</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">Road Surface</label>
              <select value={surface} onChange={(e) => setSurface(e.target.value)} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs">
                <option value="Dry">Dry</option>
                <option value="Wet or damp">Wet or damp</option>
              </select>
            </div>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-lg bg-teal-600 py-2 text-xs font-semibold text-white hover:bg-teal-500 disabled:opacity-50"
          >
            {loading ? "Computing Prediction & SHAP..." : "Predict Severity"}
          </button>
        </form>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          {!result ? (
            <div className="py-16 text-center text-xs text-slate-500">
              Submit accident conditions to view class probabilities and SHAP feature contributions.
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <div className="text-xs text-slate-400">{result.model_name}</div>
                  <div className="mt-1 text-lg font-semibold text-slate-100">Predicted Severity</div>
                </div>
                <StatusBadge status={result.predicted_severity} />
              </div>

              <div className="grid grid-cols-3 gap-2 text-xs">
                {Object.entries(result.probabilities).map(([cls, prob]) => (
                  <div key={cls} className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-center">
                    <div className="text-slate-400">{cls}</div>
                    <div className="mt-1 font-semibold text-slate-100">{(prob * 100).toFixed(1)}%</div>
                  </div>
                ))}
              </div>

              {result.explanation?.contributions && result.explanation.contributions.length > 0 && (
                <div>
                  <h3 className="mb-2 text-xs font-semibold text-slate-300">
                    Local SHAP Attribution ({result.explanation.explainer})
                  </h3>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={result.explanation.contributions.slice(0, 8)} layout="vertical">
                        <XAxis type="number" stroke="#94a3b8" fontSize={10} />
                        <YAxis type="category" dataKey="feature" width={150} stroke="#94a3b8" fontSize={10} />
                        <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b", color: "#f1f5f9" }} />
                        <Bar dataKey="shap_value">
                          {result.explanation.contributions.slice(0, 8).map((c, idx) => (
                            <Cell key={idx} fill={c.shap_value >= 0 ? "#f43f5e" : "#10b981"} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <p className="mt-2 text-[11px] text-slate-400">{result.explanation.disclaimer}</p>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
