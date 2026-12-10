import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { apiRequest } from "../lib/api";
import { EmptyState, LoadingSkeleton, PageHeader, StatusBadge } from "../components/UiPrimitives";

interface AnalysisItem {
  id: string;
  original_filename: string;
  predicted_class: string;
  confidence: number;
  target_layer: string;
  model_version?: number;
  experiment_id?: string;
  ground_truth_label?: string | null;
  is_correct?: boolean | null;
  created_at: string;
}

const PAGE_SIZE = 12;

export function GalleryPage() {
  const [searchQ, setSearchQ] = useState("");
  const [filterCls, setFilterCls] = useState("ALL");
  const [viewKind, setViewKind] = useState<"original" | "heatmap" | "overlay">("overlay");
  const [page, setPage] = useState(1);

  const { data: items, isLoading } = useQuery({
    queryKey: ["gallery-analyses"],
    queryFn: () => apiRequest<AnalysisItem[]>("/images/analyses?limit=200"),
  });

  const filtered = (items || []).filter((it) => {
    const mCls = filterCls === "ALL" || it.predicted_class.toUpperCase() === filterCls;
    const mQ = !searchQ || it.original_filename.toLowerCase().includes(searchQ.toLowerCase());
    return mCls && mQ;
  });

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const paged = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Grad-CAM Visual Gallery"
        subtitle="Browse processed road hazard images with Original, Heatmap, and Overlay views plus ground-truth comparison."
        actions={
          <div className="flex gap-1.5">
            {(["original", "heatmap", "overlay"] as const).map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setViewKind(k)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium capitalize ${
                  viewKind === k ? "bg-[#E04F45] text-white" : "border border-[#253A4D] text-[#A7B1BA]"
                }`}
              >
                {k}
              </button>
            ))}
          </div>
        }
      />

      <div className="rs-card flex flex-wrap items-center justify-between gap-3 p-3">
        <div className="flex items-center gap-2">
          <Search className="h-4 w-4 text-[#A7B1BA]" />
          <input
            type="text"
            placeholder="Search filename..."
            value={searchQ}
            onChange={(e) => {
              setSearchQ(e.target.value);
              setPage(1);
            }}
            className="rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1 text-xs text-[#F2F4F5]"
          />
        </div>
        <select
          value={filterCls}
          onChange={(e) => {
            setFilterCls(e.target.value);
            setPage(1);
          }}
          className="rounded border border-[#253A4D] bg-[#101820] px-2.5 py-1 text-xs text-[#F2F4F5]"
        >
          <option value="ALL">All Classes</option>
          {[...new Set((items || []).map((item) => item.predicted_class))].sort().map((label) =>
            <option key={label} value={label.toUpperCase()}>{label}</option>)}
        </select>
      </div>

      {isLoading ? (
        <LoadingSkeleton rows={4} />
      ) : paged.length === 0 ? (
        <EmptyState
          title="No Grad-CAM analyses found"
          description="Run single or 23-image batch analysis on the Accident Image Analysis page to populate the gallery."
        />
      ) : (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {paged.map((it) => (
              <div key={it.id} className="rs-card p-3">
                <img
                  src={`/api/v1/images/analyses/${it.id}/gradcam?kind=${viewKind}`}
                  alt={`${it.original_filename} (${viewKind})`}
                  className="h-40 w-full rounded bg-[#101820] object-contain"
                />
                <div className="mt-2 truncate text-xs font-medium text-[#F2F4F5]">{it.original_filename}</div>
                <div className="mt-1 flex items-center justify-between text-[11px]">
                  <StatusBadge status={it.predicted_class} />
                  <span className="text-[#A7B1BA]">{(it.confidence * 100).toFixed(1)}%</span>
                </div>
                <p className="text-[11px] text-slate-400">{it.model_version ? `Model v${it.model_version} · ` : ""}{new Date(it.created_at).toLocaleString()} · {it.target_layer}</p>
                {it.experiment_id && <a className="text-xs underline" href="/experiments">Experiment {it.experiment_id.slice(0, 8)}</a>}
                {it.ground_truth_label && (
                  <div className="mt-1 text-[11px] text-[#A7B1BA]">
                    True: {it.ground_truth_label} &middot;{" "}
                    <span className={it.is_correct ? "text-emerald-400" : "text-[#E04F45]"}>
                      {it.is_correct ? "Correct" : "Incorrect"}
                    </span>
                  </div>
                )}
              </div>
            ))}
          </div>

          <div className="flex items-center justify-between text-xs text-[#A7B1BA]">
            <span>Showing {paged.length} of {filtered.length} images</span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}
                className="rounded border border-[#253A4D] px-3 py-1 disabled:opacity-40"
              >
                Prev
              </button>
              <span className="py-1">Page {page} / {totalPages}</span>
              <button
                type="button"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => p + 1)}
                className="rounded border border-[#253A4D] px-3 py-1 disabled:opacity-40"
              >
                Next
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
