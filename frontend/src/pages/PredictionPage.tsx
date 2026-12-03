import React, { useState } from "react";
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
  const [modelType, setModelType] = useState("haka");
  const [hour, setHour] = useState(22);
  const [dayOfWeek, setDayOfWeek] = useState("Friday");
  const [vehicles, setVehicles] = useState(2);
  const [weather, setWeather] = useState("Normal");
  const [light, setLight] = useState("Darkness - lights lit");
  const [junction, setJunction] = useState("No junction");
  const [surface, setSurface] = useState("Dry");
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
        title="Accident Severity Prediction &amp; Human-Readable SHAP Reasoning"
        subtitle="Classify accident conditions into Minor, Serious, or Fatal with a natural-language SHAP explanation report."
      />

      {err && <ErrorAlert message={err} />}

      <div className="grid gap-6 lg:grid-cols-12">
        <form onSubmit={handleSubmit} className="rs-card space-y-4 p-4 lg:col-span-5">
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs text-[#A7B1BA]">Model</label>
              <select value={modelType} onChange={(e) => setModelType(e.target.value)} className="w-full rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-2 text-xs text-[#F2F4F5]">
                <option value="haka">Proposed HAKA</option>
                <option value="standalone_kan">Standalone KAN</option>
                <option value="gradient_boosting">Gradient Boosting (HistGBM)</option>
                <option value="logistic_regression">Logistic Regression</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A7B1BA]">Hour of Day (0-23)</label>
              <input type="number" min={0} max={23} value={hour} onChange={(e) => setHour(Number(e.target.value))} className="w-full rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-2 text-xs text-[#F2F4F5]" />
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A7B1BA]">Day of Week</label>
              <select value={dayOfWeek} onChange={(e) => setDayOfWeek(e.target.value)} className="w-full rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-2 text-xs text-[#F2F4F5]">
                {["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].map((d) => (
                  <option key={d} value={d}>{d}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A7B1BA]">Vehicles Involved</label>
              <input type="number" min={1} max={15} value={vehicles} onChange={(e) => setVehicles(Number(e.target.value))} className="w-full rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-2 text-xs text-[#F2F4F5]" />
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A7B1BA]">Weather Conditions</label>
              <select value={weather} onChange={(e) => setWeather(e.target.value)} className="w-full rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-2 text-xs text-[#F2F4F5]">
                <option value="Normal">Normal</option>
                <option value="Raining">Raining</option>
                <option value="Fog or mist">Fog or mist</option>
                <option value="Cloudy">Cloudy</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A7B1BA]">Light Conditions</label>
              <select value={light} onChange={(e) => setLight(e.target.value)} className="w-full rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-2 text-xs text-[#F2F4F5]">
                <option value="Daylight">Daylight</option>
                <option value="Darkness - lights lit">Darkness - lights lit</option>
                <option value="Darkness - no lighting">Darkness - no lighting</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A7B1BA]">Junction Type</label>
              <select value={junction} onChange={(e) => setJunction(e.target.value)} className="w-full rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-2 text-xs text-[#F2F4F5]">
                <option value="No junction">No junction</option>
                <option value="Y Shape">Y Shape</option>
                <option value="Crossing">Crossing</option>
                <option value="T Shape">T Shape</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A7B1BA]">Road Surface</label>
              <select value={surface} onChange={(e) => setSurface(e.target.value)} className="w-full rounded-lg border border-[#253A4D] bg-[#101820] px-3 py-2 text-xs text-[#F2F4F5]">
                <option value="Dry">Dry</option>
                <option value="Wet or damp">Wet or damp</option>
              </select>
            </div>
          </div>

          <button
            type="submit"
            disabled={loading}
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
      </div>
    </div>
  );
}
