import React, { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, Trash2, Upload } from "lucide-react";
import { CsvMappingFields, readMapping } from "../components/CsvMappingFields";
import { apiRequest, ApiError } from "../lib/api";
import { useAuth } from "../lib/auth";
import { EmptyState, ErrorAlert, LoadingSkeleton, PageHeader, StatusBadge } from "../components/UiPrimitives";

interface DatasetItem {
  id: string;
  name: string;
  source?: string;
  row_count: number;
  column_count: number;
  file_hash: string;
  target_column: string;
  is_synthetic: boolean;
  status: string;
  quality_summary: {
    duplicates_removed?: number;
    leakage_columns_excluded?: string[];
    class_distribution?: Record<string, number>;
    missing_per_column?: Record<string, number>;
  };
}

export function DatasetsPage() {
  const { user } = useAuth();
  const qc = useQueryClient();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const file = files[0];
  const [dsName, setDsName] = useState("");
  const [dsSource, setDsSource] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);

  const { data: limits } = useQuery({
    queryKey: ["dataset-limits"],
    queryFn: () =>
      apiRequest<{
        max_upload_size_mb: number;
        max_dataset_rows: number;
        max_dataset_columns: number;
        allowed_extensions: string[];
      }>("/datasets/limits"),
  });

  const { data: datasets, isLoading } = useQuery({
    queryKey: ["datasets"],
    queryFn: () => apiRequest<DatasetItem[]>("/datasets"),
  });

  const activeId = selectedId || datasets?.[0]?.id || null;
  const activeDataset = datasets?.find((d) => d.id === activeId);

  const { data: preview } = useQuery({
    queryKey: ["dataset-preview", activeId],
    queryFn: () =>
      apiRequest<{ columns: string[]; records: Array<Record<string, unknown>> }>(
        `/datasets/${activeId}/preview?limit=15`
      ),
    enabled: !!activeId,
  });

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setErr(null);
    const maxMb = limits?.max_upload_size_mb ?? 50;
    const maxBytes = maxMb * 1024 * 1024;
    const allowedExts = limits?.allowed_extensions ?? [".csv", ".txt"];
    for (const item of files) {
      const ext = item.name.includes(".") ? "." + item.name.split(".").pop()!.toLowerCase() : "";
      if (!allowedExts.includes(ext)) {
        setErr(`Unsupported file type for "${item.name}". Use ${allowedExts.join(" or ")} files.`);
        return;
      }
      if (item.size === 0) {
        setErr(`Uploaded CSV file "${item.name}" is empty.`);
        return;
      }
      if (item.size > maxBytes) {
        setErr(`CSV file "${item.name}" exceeds the ${maxMb} MB file-size limit.`);
        return;
      }
    }
    setUploading(true);
    try {
      const form = e.currentTarget as HTMLFormElement;
      const metadata = new FormData(form);
      const mapping = readMapping(form);
      let count = 0;
      try {
        for (const item of files) {
          const fd = new FormData();
          if (mapping.target) fd.append("mapping", JSON.stringify(mapping));
          fd.append("source_kind", String(metadata.get("source_kind")));
          if (metadata.get("licence")) fd.append("license_name", String(metadata.get("licence")));
          fd.append("file", item);
          fd.append("name", files.length === 1 && dsName ? dsName : item.name);
          if (dsSource) fd.append("source", dsSource);
          await apiRequest("/datasets", { method: "POST", body: fd });
          count += 1;
        }
      } catch (failure) {
        throw new ApiError(`${count} of ${files.length} saved. ${files[count]?.name}: ${failure instanceof Error ? failure.message : "Upload failed"}`, 400);
      } finally {
        await qc.invalidateQueries({ queryKey: ["datasets"] });
        await qc.invalidateQueries({ queryKey: ["training-datasets"] });
      }
      setFiles([]);
      setDsName("");
      setDsSource("");
      await qc.invalidateQueries({ queryKey: ["datasets"] });
    } catch (error) {
      setErr(error instanceof ApiError ? error.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id: string) => {
    if (!confirm("Archive this dataset?")) return;
    await apiRequest(`/datasets/${id}`, { method: "DELETE" });
    setSelectedId(null);
    await qc.invalidateQueries({ queryKey: ["datasets"] });
  };

  return (
    <div>
      <PageHeader
        title="Dataset Management &amp; Data Quality"
        subtitle="Upload validated CSV datasets, inspect schema/missingness, and verify leakage exclusion."
      />

      {err && <div className="mb-4"><ErrorAlert message={err} /></div>}

      {(user?.role === "ADMIN" || user?.role === "ANALYST") && (
        <form onSubmit={handleUpload} className="mb-6 grid gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 sm:grid-cols-4">
          <input
            type="file" multiple
            accept=".csv,.txt"
            required
            onChange={(e) => setFiles(Array.from(e.target.files || []))}
            className="text-xs text-slate-300 file:mr-3 file:rounded-md file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-teal-300"
          />
          <input
            type="text"
            placeholder="Dataset name"
            value={dsName}
            onChange={(e) => setDsName(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100"
          />
          <input
            type="text"
            placeholder="Source / Publisher"
            value={dsSource}
            onChange={(e) => setDsSource(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100"
          />
          <select name="source_kind" aria-label="Source type" className="bg-slate-950 p-2">
            <option value="unknown">Source type unknown</option><option value="real">Real data</option><option value="synthetic">Synthetic data</option>
          </select>
          <input name="licence" placeholder="Licence" className="bg-slate-950 p-2" />
          <div className="sm:col-span-2"><CsvMappingFields file={file} />{files.length > 1 && <p>One mapping applies to all selected files. Upload files with different headers separately.</p>}</div>
          <button
            type="submit"
            disabled={uploading || !file}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-teal-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-teal-500 disabled:opacity-50"
          >
            <Upload className="h-3.5 w-3.5" />
            {uploading ? "Validating..." : "Upload CSV"}
          </button>
          <p className="sm:col-span-4 text-[11px] text-slate-400">
            Limits: up to {limits?.max_upload_size_mb ?? 50} MB per file, {(limits?.max_dataset_rows ?? 250000).toLocaleString()} rows, {(limits?.max_dataset_columns ?? 5000).toLocaleString()} columns.
          </p>
        </form>
      )}

      {isLoading ? (
        <LoadingSkeleton rows={4} />
      ) : !datasets || datasets.length === 0 ? (
        <EmptyState title="No datasets available" description="Upload a CSV file above to get started." />
      ) : (
        <div className="grid gap-6 lg:grid-cols-3">
          <div className="space-y-3">
            {datasets.map((d) => (
              <div
                key={d.id}
                onClick={() => setSelectedId(d.id)}
                className={`cursor-pointer rounded-xl border p-4 transition-colors ${
                  d.id === activeId
                    ? "border-teal-500/50 bg-teal-500/10"
                    : "border-slate-800 bg-slate-900/60 hover:border-slate-700"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="text-sm font-semibold text-slate-100">{d.name}</div>
                  <StatusBadge status={d.is_synthetic ? "SYNTHETIC" : d.status} />
                </div>
                <div className="mt-1 text-xs text-slate-400">
                  {d.row_count.toLocaleString()} rows &middot; {d.column_count} cols
                </div>
                <div className="mt-2 truncate font-mono text-[10px] text-slate-500">
                  SHA256: {d.file_hash}
                </div>
                <div className="mt-3 flex items-center gap-2">
                  <a
                    href={`/api/v1/datasets/${d.id}/download`}
                    onClick={(e) => e.stopPropagation()}
                    className="inline-flex items-center gap-1 rounded border border-slate-700 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
                  >
                    <Download className="h-3 w-3" /> CSV
                  </a>
                  {(user?.role === "ADMIN" || user?.role === "ANALYST") && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleDelete(d.id);
                      }}
                      className="inline-flex items-center gap-1 rounded border border-rose-500/30 px-2 py-1 text-[11px] text-rose-300 hover:bg-rose-500/10"
                    >
                      <Trash2 className="h-3 w-3" /> Archive
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>

          <div className="lg:col-span-2 space-y-4">
            {activeDataset && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <h2 className="text-sm font-semibold text-slate-200">Quality &amp; Leakage Shield Report</h2>
                <div className="mt-3 grid gap-3 sm:grid-cols-3 text-xs">
                  <div className="rounded-lg bg-slate-950/60 p-3">
                    <div className="text-slate-400">Target Column</div>
                    <div className="mt-1 font-semibold text-teal-300">{activeDataset.target_column}</div>
                  </div>
                  <div className="rounded-lg bg-slate-950/60 p-3">
                    <div className="text-slate-400">Duplicates Removed</div>
                    <div className="mt-1 font-semibold text-slate-100">
                      {activeDataset.quality_summary?.duplicates_removed ?? 0}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-950/60 p-3">
                    <div className="text-slate-400">Leakage Columns Excluded</div>
                    <div className="mt-1 font-semibold text-amber-300">
                      {activeDataset.quality_summary?.leakage_columns_excluded?.length ?? 0}
                    </div>
                  </div>
                </div>
                {activeDataset.quality_summary?.leakage_columns_excluded &&
                  activeDataset.quality_summary.leakage_columns_excluded.length > 0 && (
                    <div className="mt-3 text-xs text-slate-400">
                      Excluded: {activeDataset.quality_summary.leakage_columns_excluded.join(", ")}
                    </div>
                  )}
              </div>
            )}

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <h2 className="mb-3 text-sm font-semibold text-slate-200">Dataset Row Preview</h2>
              {preview && preview.records.length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-slate-400">
                      <tr>
                        {preview.columns.slice(0, 8).map((c) => (
                          <th key={c} className="px-2 py-2 font-medium">{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {preview.records.map((row, i) => (
                        <tr key={i}>
                          {preview.columns.slice(0, 8).map((c) => (
                            <td key={c} className="max-w-[140px] truncate px-2 py-1.5 text-slate-300">
                              {String(row[c] ?? "")}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="text-xs text-slate-500">Select a dataset to preview rows.</div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
