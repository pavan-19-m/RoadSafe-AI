import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";
import { AlertTriangle, MapPin } from "lucide-react";
import { apiRequest } from "../lib/api";
import { EmptyState, ErrorAlert, LoadingSkeleton, PageHeader } from "../components/UiPrimitives";

interface HotspotResp {
  dataset_id: string;
  dataset_name: string;
  is_synthetic: boolean;
  has_coordinates: boolean;
  location_hotspots: Array<{
    location: string;
    total_accidents: number;
    fatal_count: number;
    serious_count: number;
    minor_count: number;
    fatal_rate_pct: number;
    latitude: number | null;
    longitude: number | null;
  }>;
  high_risk_corridors: Array<{
    corridor: string;
    total_accidents: number;
    fatal_count: number;
    fatal_rate_pct: number;
  }>;
  disclaimer: string;
}

export function HotspotsPage() {
  const { data: datasets } = useQuery({
    queryKey: ["datasets"],
    queryFn: () => apiRequest<Array<{ id: string; name: string }>>("/datasets"),
  });
  const [selectedDs, setSelectedDs] = useState("");
  const dsId = selectedDs || datasets?.[0]?.id || "";

  const { data, isLoading, error } = useQuery({
    queryKey: ["hotspots", dsId],
    queryFn: () => apiRequest<HotspotResp>(`/datasets/${dsId}/hotspots`),
    enabled: !!dsId,
  });

  if (!datasets || datasets.length === 0) {
    return (
      <div>
        <PageHeader title="Hotspot Analytics" />
        <EmptyState title="No datasets available" description="Upload a dataset with city or road-area columns first." />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Hotspot &amp; Area Risk Analytics"
        subtitle="Empirical severity aggregation by observed geographic or road-area attributes (never fabricated)."
        actions={
          <select
            value={dsId}
            onChange={(e) => setSelectedDs(e.target.value)}
            className="rounded-lg border border-[#253A4D] bg-[#172633] px-3 py-1.5 text-xs text-[#F2F4F5]"
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>{d.name}</option>
            ))}
          </select>
        }
      />

      {isLoading ? (
        <LoadingSkeleton rows={4} />
      ) : error ? (
        <ErrorAlert message={(error as Error).message} />
      ) : data ? (
        <>
          <div className={`flex items-start gap-2 rounded-lg border p-3 text-xs ${
            data.is_synthetic
              ? "border-amber-500/30 bg-amber-500/10 text-amber-200"
              : "border-[#253A4D] bg-[#172633] text-[#A7B1BA]"
          }`}>
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#E04F45]" />
            <span>{data.disclaimer}</span>
          </div>

          {data.location_hotspots.length === 0 ? (
            <EmptyState
              title="No location/area columns in this dataset"
              description="Selected dataset does not contain city or area_accident_occured columns."
            />
          ) : (
            <div className="grid gap-6 lg:grid-cols-2">
              <div className="rs-card p-4">
                <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-[#F2F4F5]">
                  <MapPin className="h-4 w-4 text-[#E04F45]" />
                  Fatal Rate (%) by Location / Area
                </h2>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={data.location_hotspots.slice(0, 10)}>
                      <XAxis dataKey="location" stroke="#A7B1BA" fontSize={10} />
                      <YAxis stroke="#A7B1BA" fontSize={11} />
                      <Tooltip contentStyle={{ backgroundColor: "#172633", borderColor: "#253A4D", color: "#F2F4F5" }} />
                      <Bar dataKey="fatal_rate_pct" name="Fatal Rate %" fill="#E04F45" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rs-card overflow-x-auto p-4">
                <h2 className="mb-3 text-sm font-semibold text-[#F2F4F5]">Top Risk Areas &amp; Corridors</h2>
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#253A4D] text-[#A7B1BA]">
                      <th className="py-2">Location / Area</th>
                      <th className="py-2">Total</th>
                      <th className="py-2">Fatal</th>
                      <th className="py-2">Fatal %</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.location_hotspots.slice(0, 12).map((h) => (
                      <tr key={h.location} className="border-b border-[#253A4D]/50">
                        <td className="py-2 text-[#F2F4F5]">{h.location}</td>
                        <td className="py-2 font-mono text-[#A7B1BA]">{h.total_accidents}</td>
                        <td className="py-2 font-mono text-[#E04F45]">{h.fatal_count}</td>
                        <td className="py-2 font-mono text-[#F2F4F5]">{h.fatal_rate_pct}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      ) : null}
    </div>
  );
}
