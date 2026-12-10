import React, { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, FileText } from "lucide-react";
import { apiRequest, ApiError } from "../lib/api";
import { useAuth } from "../lib/auth";
import { EmptyState, ErrorAlert, LoadingSkeleton, PageHeader } from "../components/UiPrimitives";

interface ReportItem {
  id: string;
  title: string;
  report_type: string;
  format: string;
  created_at: string;
}

export function ReportsPage() {
  const { user } = useAuth();
  const qc = useQueryClient();
  const [title, setTitle] = useState("RoadSafe AI Model Evaluation Report");
  const [selectedContent, setSelectedContent] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const { data: reports, isLoading } = useQuery({
    queryKey: ["reports"],
    queryFn: () => apiRequest<ReportItem[]>("/reports"),
  });

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    try {
      await apiRequest("/reports", {
        method: "POST",
        body: JSON.stringify({ title, report_type: "evaluation_summary" }),
      });
      await qc.invalidateQueries({ queryKey: ["reports"] });
    } catch (error) {
      setErr(error instanceof ApiError ? error.message : "Failed to generate report");
    }
  };

  const viewReport = async (id: string) => {
    const res = await apiRequest<{ content: string }>(`/reports/${id}`);
    setSelectedContent(res.content);
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Research Reports"
        subtitle="Generate, print and download evaluation reports from registered models."
      />

      {err && <ErrorAlert message={err} />}

      {(user?.role === "ADMIN" || user?.role === "ANALYST") && (
        <form onSubmit={handleGenerate} className="flex flex-wrap gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <input
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            required
            className="flex-1 min-w-[220px] rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
          />
          <button
            type="submit"
            className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-xs font-semibold text-white hover:bg-teal-500"
          >
            <FileText className="h-3.5 w-3.5" /> Generate Report
          </button>
        </form>
      )}

      {isLoading ? (
        <LoadingSkeleton rows={3} />
      ) : !reports || reports.length === 0 ? (
        <EmptyState title="No reports generated yet" description="Generate a report above to export model benchmark results." />
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="space-y-2">
            {reports.map((r) => (
              <div
                key={r.id}
                onClick={() => viewReport(r.id)}
                className="flex cursor-pointer items-center justify-between rounded-xl border border-slate-800 bg-slate-900/70 p-4 hover:border-slate-700"
              >
                <div>
                  <div className="text-sm font-medium text-slate-100">{r.title}</div>
                  <div className="text-xs text-slate-400">{r.report_type} &middot; {new Date(r.created_at).toLocaleString()}</div>
                </div>
                <div className="flex gap-2"><a
                  href={`/api/v1/reports/${r.id}/download`}
                  onClick={(e) => e.stopPropagation()}
                  className="inline-flex items-center gap-1 rounded border border-slate-700 px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5" /> .md
                </a>
                <a href={`/api/v1/reports/${r.id}/download?output_format=csv`}
                  onClick={(e) => e.stopPropagation()}
                  className="rounded border border-slate-700 px-2.5 py-1 text-xs text-slate-300">CSV</a></div>
              </div>
            ))}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">Report Preview</h2>
            {selectedContent && <button className="mb-2 underline" onClick={() => {
              const preview = window.open("", "_blank", "width=840,height=720");
              if (!preview) { setErr("Allow the print preview popup and try again."); return; }
              preview.opener = null;
              preview.document.title = "RoadSafe AI Evaluation Report";
              const text = preview.document.createElement("pre");
              text.style.whiteSpace = "pre-wrap";
              text.textContent = selectedContent;
              preview.document.body.appendChild(text);
              preview.print();
            }}>Print Report</button>}
            <pre className="max-h-96 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-950 p-3 text-xs text-slate-300">
              {selectedContent || "Select a report to preview its Markdown contents."}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}
