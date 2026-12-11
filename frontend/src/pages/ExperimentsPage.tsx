import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiRequest } from "../lib/api";
import { LoadingSkeleton, PageHeader, StatusBadge } from "../components/UiPrimitives";

interface TrainingJob {
  id: string;
  model_type: string;
  status: string;
  progress: number;
  created_at: string;
  completed_at?: string | null;
  configuration: Record<string, unknown>;
  error_message?: string;
  logs: string[];
}

interface BatchExp {
  id: string;
  name: string;
  dataset_source: string;
  total_processed: number;
  total_selected: number;
  metrics: { accuracy?: number; macro_f1?: number };
  created_at: string;
}

export function ExperimentsPage() {
  const [notice, setNotice] = useState("");
  const { data: jobs, isLoading: jobsLoading } = useQuery({
    queryKey: ["exp-training-jobs"],
    queryFn: () => apiRequest<TrainingJob[]>("/training"), refetchInterval: 3000,
  });

  const { data: batches, isLoading: batchLoading } = useQuery({
    queryKey: ["exp-image-batches"],
    queryFn: () => apiRequest<BatchExp[]>("/images/experiments"),
  });

  return (
    <div className="space-y-6">
      <PageHeader
        title="Experiment History"
        subtitle="Training runs, unseen CSV jobs and image Grad-CAM experiments."
      />

      {notice && <p role="status">{notice}</p>}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rs-card p-4">
          <h2 className="mb-3 text-sm font-semibold text-[#F2F4F5]">Training and CSV Jobs</h2>
          {jobsLoading ? (
            <LoadingSkeleton rows={3} />
          ) : (
            <div className="space-y-2 text-xs">
              {(jobs || []).map((j) => (
                <div key={j.id} className="flex items-center justify-between rounded-lg border border-[#253A4D] bg-[#101820] p-3">
                  <div>
                    <div className="font-medium text-[#F2F4F5]">{j.model_type}</div>
                    <div className="text-[11px] text-[#A7B1BA]">{new Date(j.created_at).toLocaleString()} · {Math.round(j.progress * 100)}%</div>
                    {j.error_message && <p className="text-red-300">{j.error_message}</p>}
                    {j.model_type === "batch_shap" && ["INTERRUPTED", "CANCELLED", "FAILED"].includes(j.status) &&
                      <button className="underline" onClick={async () => {
                        try {
                          await apiRequest(`/predictions/batch-jobs/${j.id}/resume`, { method: "POST" });
                          setNotice("Batch resume queued.");
                        } catch (error) {
                          setNotice(error instanceof Error ? error.message : "Resume failed");
                        }
                      }}>Resume SHAP batch</button>}
                    <details className="mt-1">
                      <summary>Configuration and logs</summary>
                      <pre className="max-h-64 max-w-sm overflow-auto whitespace-pre-wrap">{JSON.stringify(j.configuration, null, 2)}</pre>
                      <ul>{j.logs.map((log, index) => <li key={index}>{log}</li>)}</ul>
                    </details>
                  </div>
                  <StatusBadge status={j.status} />
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rs-card p-4">
          <h2 className="mb-3 text-sm font-semibold text-[#F2F4F5]">Image Batch Experiments</h2>
          {batchLoading ? (
            <LoadingSkeleton rows={3} />
          ) : (
            <div className="space-y-2 text-xs">
              {(batches || []).map((b) => (
                <div key={b.id} className="rounded-lg border border-[#253A4D] bg-[#101820] p-3">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-[#F2F4F5]">{b.name}</span>
                    <span className="text-[#E04F45] font-mono">
                      {b.total_processed}/{b.total_selected} images
                    </span>
                  </div>
                  <div className="mt-1 text-[11px] text-[#A7B1BA]">
                    {b.dataset_source} &middot; Acc:{" "}
                    {b.metrics.accuracy != null ? `${(b.metrics.accuracy * 100).toFixed(1)}%` : "N/A"} &middot; Macro-F1:{" "}
                    {b.metrics.macro_f1 != null ? b.metrics.macro_f1.toFixed(4) : "N/A"}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
