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
  const { data: jobs, isLoading: jobsLoading } = useQuery({
    queryKey: ["exp-training-jobs"],
    queryFn: () => apiRequest<TrainingJob[]>("/training"),
  });

  const { data: batches, isLoading: batchLoading } = useQuery({
    queryKey: ["exp-image-batches"],
    queryFn: () => apiRequest<BatchExp[]>("/images/experiments"),
  });

  return (
    <div className="space-y-6">
      <PageHeader
        title="Experiment History"
        subtitle="Persisted tabular training runs and 20+ image Grad-CAM batch experiments."
      />

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rs-card p-4">
          <h2 className="mb-3 text-sm font-semibold text-[#F2F4F5]">Tabular Training Jobs</h2>
          {jobsLoading ? (
            <LoadingSkeleton rows={3} />
          ) : (
            <div className="space-y-2 text-xs">
              {(jobs || []).map((j) => (
                <div key={j.id} className="flex items-center justify-between rounded-lg border border-[#253A4D] bg-[#101820] p-3">
                  <div>
                    <div className="font-medium text-[#F2F4F5]">{j.model_type}</div>
                    <div className="text-[11px] text-[#A7B1BA]">{new Date(j.created_at).toLocaleString()}</div>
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
