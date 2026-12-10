import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { apiRequest } from "../lib/api";
import { useAuth } from "../lib/auth";
import { ErrorAlert, PageHeader, StatusBadge } from "../components/UiPrimitives";

export function SettingsPage() {
  const { user } = useAuth();
  const client = useQueryClient();
  const [message, setMessage] = useState("");
  const [failure, setFailure] = useState("");
  const { data: profile } = useQuery({
    queryKey: ["experiment-settings"],
    queryFn: () => apiRequest<{ version: string | null; settings: Record<string, number | string> }>("/settings/experiments"),
    enabled: user?.role === "ADMIN",
  });
  const controls = [
    ["epochs", "Maximum tabular epochs", 2, 100, 1], ["batch_size", "Tabular batch size", 16, 512, 1],
    ["learning_rate", "Tabular learning rate", 0.00001, 0.1, 0.00001], ["random_seed", "Random seed", 0, 999999, 1],
    ["image_epochs", "Maximum image epochs", 1, 30, 1], ["shap_samples", "SHAP evaluations", 32, 256, 1],
    ["shap_chunk_size", "SHAP checkpoint rows", 1, 100, 1], ["early_stopping_patience", "Early stopping patience", 1, 20, 1],
    ["max_training_jobs", "Concurrent training jobs", 1, 2, 1],
  ] as const;
  return (
    <div className="space-y-6">
      <PageHeader title="Profile &amp; Settings" subtitle="Account identity, role permissions, and session details." />
      <div className="max-w-xl rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3 text-sm">
        <div className="flex justify-between border-b border-slate-800 pb-2">
          <span className="text-slate-400">Full Name</span>
          <span className="font-medium text-slate-100">{user?.full_name}</span>
        </div>
        <div className="flex justify-between border-b border-slate-800 pb-2">
          <span className="text-slate-400">Email</span>
          <span className="font-medium text-slate-100">{user?.email}</span>
        </div>
        <div className="flex justify-between border-b border-slate-800 pb-2">
          <span className="text-slate-400">Assigned Role</span>
          <StatusBadge status={user?.role || "VIEWER"} />
        </div>
        <div className="flex justify-between">
          <span className="text-slate-400">Account Status</span>
          <StatusBadge status={user?.is_active ? "ACTIVE" : "INACTIVE"} />
        </div>
      </div>
      {profile && <form className="rs-card max-w-xl space-y-3 p-5" key={profile.version || "defaults"}
        onSubmit={async (event) => {
          event.preventDefault();
          setFailure("");
          setMessage("");
          const values = new FormData(event.currentTarget);
          const numeric = Object.fromEntries(controls.map(([field]) => [field, Number(values.get(field))]));
          try {
            await apiRequest("/settings/experiments", { method: "PUT",
              body: JSON.stringify({ ...numeric, imbalance: values.get("imbalance") }) });
            await client.invalidateQueries({ queryKey: ["experiment-settings"] });
            setMessage("Defaults saved for new experiments.");
          } catch (error) {
            setFailure(error instanceof Error ? error.message : "Could not save defaults");
          }
        }}>
        <h2>Experiment Defaults</h2>
        <div className="grid gap-3 sm:grid-cols-2">
          {controls.map(([field, label, min, max, step]) => <label className="text-sm" key={field}>{label}
            <input className="block w-full bg-slate-950 p-2" name={field} type="number" min={min} max={max}
              step={step} required defaultValue={profile.settings[field]} />
          </label>)}
          <label className="text-sm">HAKA/KAN class weights
            <select name="imbalance" className="block w-full bg-slate-950 p-2" defaultValue={profile.settings.imbalance}>
              <option value="weighted">Weighted cross-entropy</option><option value="unweighted">Unweighted cross-entropy</option>
            </select>
          </label>
        </div>
        <button className="rs-btn-primary px-3 py-2">Save Defaults</button>
        {message && <p role="status">{message}</p>}
        {failure && <ErrorAlert message={failure} />}
      </form>}

    </div>
  );
}
