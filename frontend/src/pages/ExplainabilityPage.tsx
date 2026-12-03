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
  reasoning_report: ShapReasoningData;
}

export function ExplainabilityPage() {
  const { user } = useAuth();
  const [modelType, setModelType] = useState("haka");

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

      {user?.role === "VIEWER" ? (
        <ErrorAlert message="VIEWER accounts cannot trigger live SHAP computations. Sign in as ANALYST or ADMIN." />
      ) : isLoading ? (
        <LoadingSkeleton rows={5} />
      ) : error ? (
        <ErrorAlert message={(error as Error).message} />
      ) : data?.reasoning_report ? (
        <ShapReasoningReport report={data.reasoning_report} />
      ) : null}
    </div>
  );
}
