import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Maximize2, Minimize2, Search, X, ZoomIn } from "lucide-react";
import { apiRequest } from "../lib/api";
import { EmptyState, LoadingSkeleton, PageHeader, StatusBadge } from "../components/UiPrimitives";

interface AnalysisItem {
  id: string;
  original_filename: string;
  task_type?: string;
  predicted_class: string;
  confidence: number;
  target_layer: string;
  target_class_explained?: string;
  probabilities?: Record<string, number>;
  model_version?: number;
  model_name?: string;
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

  const [selected, setSelected] = useState<AnalysisItem | null>(null);
  const [opacity, setOpacity] = useState(45);
  const [zoom, setZoom] = useState<1 | 1.5 | 2>(1);
  const [fullscreen, setFullscreen] = useState(false);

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
        title="Grad-CAM Studio &amp; Visual Gallery"
        subtitle="Inspect Original, Standalone Heatmap, and Overlay views with adjustable opacity, zoom, and side-by-side comparison."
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
          description="Run single or 20+ image batch analysis on the Accident Image Analysis page to populate the gallery."
        />
      ) : (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {paged.map((it) => (
              <button
                key={it.id}
                type="button"
                onClick={() => {
                  setSelected(it);
                  setZoom(1);
                  setFullscreen(false);
                }}
                className="rs-card p-3 text-left transition-colors hover:border-[#E04F45]/60"
              >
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
                <p className="text-[11px] text-slate-400">{it.model_version ? `${it.model_name || "Model"} v${it.model_version} · ` : ""}{it.task_type?.replaceAll("_", " ")} · {new Date(it.created_at).toLocaleString()} · {it.target_layer}</p>
                {it.experiment_id && <a className="text-xs underline" href="/experiments">Experiment {it.experiment_id.slice(0, 8)}</a>}
                {it.ground_truth_label && (
                  <div className="mt-1 text-[11px] text-[#A7B1BA]">
                    True: {it.ground_truth_label} &middot;{" "}
                    <span className={it.is_correct ? "text-emerald-400" : "text-[#E04F45]"}>
                      {it.is_correct ? "Correct" : "Incorrect"}
                    </span>
                  </div>
                )}
              </button>
            ))}
          </div>

          <div className="flex items-center justify-between text-xs text-[#A7B1BA]">
            <span>
              Showing {paged.length} of {filtered.length} analyses (Page {page} / {totalPages})
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}
                className="rounded border border-[#253A4D] px-3 py-1 disabled:opacity-40"
              >
                Previous
              </button>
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

      {selected && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4">
          <div
            className={`rs-card flex flex-col gap-4 overflow-y-auto p-5 ${
              fullscreen ? "h-full w-full" : "max-h-[90vh] w-full max-w-5xl"
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#253A4D] pb-3">
              <div>
                <h2 className="text-sm font-semibold text-[#F2F4F5]">{selected.original_filename}</h2>
                <p className="text-xs text-[#A7B1BA]">
                  Target Layer: <code className="text-[#F2F4F5]">{selected.target_layer}</code> &middot; Class:{" "}
                  <strong className="text-[#F2F4F5]">{selected.predicted_class}</strong> (
                  {(selected.confidence * 100).toFixed(1)}%)
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setZoom((z) => (z === 1 ? 1.5 : z === 1.5 ? 2 : 1))}
                  className="inline-flex items-center gap-1 rounded border border-[#253A4D] px-2.5 py-1 text-xs text-[#F2F4F5]"
                >
                  <ZoomIn className="h-3.5 w-3.5" />
                  {zoom}x
                </button>
                <button
                  type="button"
                  onClick={() => setFullscreen((f) => !f)}
                  className="inline-flex items-center gap-1 rounded border border-[#253A4D] px-2.5 py-1 text-xs text-[#F2F4F5]"
                >
                  {fullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
                  {fullscreen ? "Exit" : "Fullscreen"}
                </button>
                <button
                  type="button"
                  onClick={() => setSelected(null)}
                  className="rounded border border-[#253A4D] p-1 text-[#A7B1BA] hover:text-white"
                  aria-label="Close studio"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            <div className="flex items-center gap-3 text-xs text-[#A7B1BA]">
              <span>Live Heatmap Opacity:</span>
              <input
                type="range"
                min={0}
                max={100}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="w-48 accent-[#E04F45]"
              />
              <span className="font-mono text-[#F2F4F5]">{opacity}%</span>
            </div>

            <p className="text-xs text-slate-300">
              {selected.model_name || "Model"}{selected.model_version != null && ` v${selected.model_version}`}
              {selected.task_type && ` · ${selected.task_type.replaceAll("_", " ")}`}
              {selected.target_class_explained && ` · Grad-CAM target: ${selected.target_class_explained}`}
              {selected.target_class_explained && selected.probabilities?.[selected.target_class_explained] != null &&
                ` · Target probability: ${(100 * selected.probabilities[selected.target_class_explained]).toFixed(2)}%`}

            </p>
            <div className="grid gap-4 md:grid-cols-3">
              <div className="space-y-1.5">
                <div className="text-xs font-medium text-[#A7B1BA]">Original Image</div>
                <div className="overflow-auto rounded border border-[#253A4D] bg-[#101820] p-2">
                  <img
                    src={`/api/v1/images/analyses/${selected.id}/gradcam?kind=original`}
                    alt="Original"
                    style={{ transform: `scale(${zoom})`, transformOrigin: "center" }}
                    className="mx-auto max-h-64 object-contain transition-transform"
                  />
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-xs font-medium text-[#A7B1BA]">Standalone Grad-CAM Heatmap</div>
                <div className="overflow-auto rounded border border-[#253A4D] bg-[#101820] p-2">
                  <img
                    src={`/api/v1/images/analyses/${selected.id}/gradcam?kind=heatmap`}
                    alt="Heatmap"
                    style={{ transform: `scale(${zoom})`, transformOrigin: "center" }}
                    className="mx-auto max-h-64 object-contain transition-transform"
                  />
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-xs font-medium text-[#A7B1BA]">Adjustable Blend Overlay ({opacity}%)</div>
                <div className="relative overflow-auto rounded border border-[#253A4D] bg-[#101820] p-2">
                  <div className="relative mx-auto flex max-h-64 items-center justify-center" style={{ transform: `scale(${zoom})` }}>
                    <img
                      src={`/api/v1/images/analyses/${selected.id}/gradcam?kind=original`}
                      alt="Blend Base"
                      className="max-h-64 object-contain"
                    />
                    <img
                      src={`/api/v1/images/analyses/${selected.id}/gradcam?kind=heatmap`}
                      alt="Blend Heatmap"
                      style={{ opacity: opacity / 100 }}
                      className="pointer-events-none absolute inset-0 mx-auto max-h-64 object-contain mix-blend-screen"
                    />
                  </div>
                </div>
              </div>
            </div>

            <p className="rounded-lg border border-[#253A4D] bg-[#101820] p-3 text-xs text-[#A7B1BA]">
              Grad-CAM highlights spatial regions in <code className="text-[#F2F4F5]">{selected.target_layer}</code> that
              positively influenced the CNN logit for <strong className="text-[#F2F4F5]">{selected.target_class_explained || "an unspecified target class"}</strong>.
              Grad-CAM is not object detection and does not prove accident causation.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
