import { useState } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import { StatusBadge } from "./UiPrimitives";

export interface ShapReasoningData {
  A_predicted_severity: {
    predicted_class: string;
    probabilities: Record<string, number>;
    model_name: string;
    model_type: string;
    scope: string;
  };
  B_main_factors_influencing_prediction: {
    concise_rationale: string;
    factors: Array<{
      feature: string;
      summary: string;
      direction: string;
      raw_value: number;
    }>;
  };
  C_driver_related_factors: string[];
  D_road_related_factors: string[];
  E_environmental_factors: string[];
  F_vehicle_and_safety_factors: {
    vehicle_factors: string[];
    safety_equipment_factors: string[];
  };
  G_what_the_model_cannot_determine: string[];
  H_technical_explanation: {
    explainer: string;
    raw_shap_values: Array<Record<string, unknown>>;
  };
}

export function ShapReasoningReport({ report }: { report: ShapReasoningData }) {
  const [showTech, setShowTech] = useState(false);

  return (
    <div className="space-y-4 text-xs">
      {/* A. Predicted Severity */}
      <div className="rs-card p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="font-mono text-[10px] uppercase tracking-wider text-[#E04F45]">
              A. Predicted Severity // {report.A_predicted_severity.scope}
            </div>
            <div className="mt-1 text-sm font-semibold text-[#F2F4F5]">
              {report.A_predicted_severity.model_name}
            </div>
          </div>
          <StatusBadge status={report.A_predicted_severity.predicted_class} />
        </div>
        {Object.keys(report.A_predicted_severity.probabilities).length > 0 && (
          <div className="mt-3 grid grid-cols-3 gap-2">
            {Object.entries(report.A_predicted_severity.probabilities).map(([cls, p]) => (
              <div key={cls} className="rounded-lg border border-[#253A4D] bg-[#101820] p-2 text-center">
                <div className="text-[#A7B1BA]">{cls}</div>
                <div className="mt-0.5 font-semibold text-[#F2F4F5]">{(p * 100).toFixed(1)}%</div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* B. Main Factors Influencing Prediction */}
      <div className="rs-card p-4">
        <div className="font-mono text-[10px] uppercase tracking-wider text-[#E04F45]">
          B. Main Factors Influencing the Prediction
        </div>
        <p className="mt-2 leading-relaxed text-[#F2F4F5]">
          {report.B_main_factors_influencing_prediction.concise_rationale}
        </p>
        <ul className="mt-3 space-y-2">
          {report.B_main_factors_influencing_prediction.factors.map((f, idx) => (
            <li key={idx} className="rounded-lg border border-[#253A4D] bg-[#101820] p-2.5 text-[#A7B1BA]">
              {f.summary}
            </li>
          ))}
        </ul>
      </div>

      {/* C, D, E, F Grouped Factors */}
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rs-card p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-[#E04F45]">
            C. Driver-Related Factors
          </div>
          <ul className="mt-2 list-disc space-y-1 pl-4 text-[#A7B1BA]">
            {report.C_driver_related_factors.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
        </div>

        <div className="rs-card p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-[#E04F45]">
            D. Road-Related Factors
          </div>
          <ul className="mt-2 list-disc space-y-1 pl-4 text-[#A7B1BA]">
            {report.D_road_related_factors.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
        </div>

        <div className="rs-card p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-[#E04F45]">
            E. Environmental Factors
          </div>
          <ul className="mt-2 list-disc space-y-1 pl-4 text-[#A7B1BA]">
            {report.E_environmental_factors.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
        </div>

        <div className="rs-card p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-[#E04F45]">
            F. Vehicle and Safety Factors
          </div>
          <ul className="mt-2 list-disc space-y-1 pl-4 text-[#A7B1BA]">
            {report.F_vehicle_and_safety_factors.vehicle_factors.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
            {report.F_vehicle_and_safety_factors.safety_equipment_factors.map((line, i) => (
              <li key={`s-${i}`} className="text-[#F2F4F5]">{line}</li>
            ))}
          </ul>
        </div>
      </div>

      {/* G. What the Model Cannot Determine */}
      <div className="rs-card border-[#E04F45]/35 p-4">
        <div className="font-mono text-[10px] uppercase tracking-wider text-[#E04F45]">
          G. What the Model Cannot Determine
        </div>
        <ul className="mt-2 list-disc space-y-1 pl-4 text-[#A7B1BA]">
          {report.G_what_the_model_cannot_determine.map((line, i) => (
            <li key={i}>{line}</li>
          ))}
        </ul>
      </div>

      {/* H. Technical Explanation (Optional / Collapsible) */}
      <div className="rs-card p-4">
        <button
          type="button"
          onClick={() => setShowTech((v) => !v)}
          className="flex w-full items-center justify-between text-left font-mono text-[11px] font-semibold uppercase tracking-wider text-[#F2F4F5]"
        >
          <span>H. Technical Explanation ({report.H_technical_explanation.explainer})</span>
          {showTech ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
        </button>
        {showTech && (
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-[11px]">
              <thead className="border-b border-[#253A4D] text-[#A7B1BA]">
                <tr>
                  <th className="py-1.5 pr-3">Preprocessed Feature</th>
                  <th className="py-1.5 pr-3">SHAP Value / Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#253A4D]/60 font-mono">
                {report.H_technical_explanation.raw_shap_values.map((row, idx) => (
                  <tr key={idx}>
                    <td className="py-1.5 pr-3 text-[#F2F4F5]">{String(row.feature)}</td>
                    <td className="py-1.5 pr-3 text-[#A7B1BA]">
                      {row.shap_value != null
                        ? Number(row.shap_value).toFixed(6)
                        : `${Number(row.mean_abs_shap ?? 0).toFixed(6)} (${row.importance_pct ?? 0}%)`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
