import { useState, type FormEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";
import { apiRequest } from "../lib/api";
import { useAuth } from "../lib/auth";
import { ErrorAlert, PageHeader, StatusBadge } from "../components/UiPrimitives";

const algorithms = ["haka", "standalone_kan", "logistic_regression", "gradient_boosting", "random_forest", "majority"];
const input = "rounded border border-slate-700 bg-slate-950 p-2";
interface Dataset { id: string; name: string; row_count: number; selected_features: string[]; is_synthetic: boolean }
interface Job {
  id: string; model_type: string; status: string; progress: number; logs: string[];
  error_message?: string; started_at?: string; completed_at?: string;
  epoch_history: Array<{ epoch: number; train_loss: number; val_loss: number; val_macro_f1: number; model_type: string }>;
  configuration: { data_validation?: unknown };
}
export function TrainingPage() {
  const { user } = useAuth();
  const [ids, setIds] = useState<string[]>([]);
  const [excluded, setExcluded] = useState<string[]>([]);
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState("haka");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const cache = useQueryClient();
  const { data: datasets = [] } = useQuery({ queryKey: ["training-datasets"],
    queryFn: async () => {
      const rows: Dataset[] = [];
      for (let offset = 0; ; offset += 200) {
        const page = await apiRequest<Dataset[]>(`/datasets?limit=200&offset=${offset}`);
        rows.push(...page);
        if (page.length < 200) return rows;
      }
    },
  });
  const { data: jobs = [] } = useQuery({ queryKey: ["training-jobs"],
    queryFn: () => apiRequest<Job[]>("/training"), refetchInterval: 2000 });
  const visible = datasets.filter((dataset) => dataset.name.toLowerCase().includes(search.toLowerCase()));
  const chosen = datasets.filter((dataset) => ids.includes(dataset.id));
  const common = chosen[0]?.selected_features.filter((name) =>
    chosen.every((dataset) => dataset.selected_features.includes(name))) ?? [];
  const features = common.filter((name) => !excluded.includes(name));
  async function act(operation: () => Promise<unknown>) {
    setBusy(true); setError("");
    try {
      await operation();
      await cache.invalidateQueries({ queryKey: ["training-jobs"] });
    } catch (failure) { setError(failure instanceof Error ? failure.message : "Training request failed"); }
    finally { setBusy(false); }
  }
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const numeric = Object.fromEntries(["epochs", "batch_size", "learning_rate", "random_seed", "early_stopping_patience"]
      .filter((name) => form.get(name) !== "").map((name) => [name, Number(form.get(name))]));
    void act(() => apiRequest("/training", { method: "POST", body: JSON.stringify({
      dataset_id: ids[0], additional_dataset_ids: ids.slice(1), features,
      model_types: selected === "all" ? algorithms : selected === "ablations" ? ["haka", "haka_no_autoencoder", "haka_no_attention", "haka_no_kan"] : [selected], external_dataset_id: form.get("external") || undefined,
      imbalance: form.get("imbalance") || undefined, tune_learning_rate: form.has("tune-learning-rate"), ...numeric,
    }) }));
  }
  return <div className="space-y-6">
    <PageHeader title="Model Training" subtitle="Select compatible datasets, run training, and inspect held-out results." />
    {error && <ErrorAlert message={error} />}
    <form onSubmit={submit} className="rs-card space-y-4 p-4">
      <label>Search datasets <input className={input} value={search} onChange={(e) => setSearch(e.target.value)} /></label>
      <div className="flex gap-4"><button type="button" onClick={() => setIds([...new Set([...ids, ...visible.map((d) => d.id)])])}>Select all shown</button>
        <button type="button" onClick={() => setIds([])}>Clear selection</button></div>
      <div className="max-h-52 overflow-auto">{visible.map((dataset) => <label className="block" key={dataset.id}>
        <input type="checkbox" checked={ids.includes(dataset.id)} onChange={(e) => setIds(e.target.checked ? [...ids, dataset.id] : ids.filter((id) => id !== dataset.id))} />
        {" "}{dataset.name} · {dataset.row_count} rows {dataset.is_synthetic && "· Synthetic"}
      </label>)}</div>
      <p>{ids.length} selected · {chosen.reduce((sum, d) => sum + d.row_count, 0)} original rows · {features.length} suggested shared predictors selected</p>
      <details><summary>Shared predictors</summary>{common.map((name) => <label className="mr-3 inline-block" key={name}>
        <input type="checkbox" checked={!excluded.includes(name)} onChange={(e) => setExcluded(e.target.checked ? excluded.filter((item) => item !== name) : [...excluded, name])} /> {name}
      </label>)}</details>
      <div className="grid gap-3 sm:grid-cols-3">
        <label>Model <select className={input} value={selected} onChange={(e) => setSelected(e.target.value)}>
          {algorithms.map((model) => <option key={model} value={model}>{model === "haka" ? "HAKA" : model.replaceAll("_", " ")}</option>)}
          <option value="all">All six benchmarks</option><option value="ablations">HAKA and three ablations</option></select></label>
        <label>Independent evaluation <select className={input} name="external"><option value="">None</option>
          {datasets.filter((d) => !ids.includes(d.id)).map((d) => <option value={d.id} key={d.id}>{d.name}</option>)}</select></label>
        <label>Class imbalance <select className={input} name="imbalance"><option value="">Use saved default</option>
          <option value="weighted">Weighted cross-entropy</option><option value="unweighted">Cross-entropy</option>
          <option value="focal">Focal loss</option><option value="balanced_sampling">Balanced sampling</option></select></label>
        {([["epochs", "Epochs", 2, 100], ["batch_size", "Batch size", 16, 512], ["learning_rate", "Learning rate", 0.00001, 0.1],
          ["random_seed", "Seed", 0, 999999], ["early_stopping_patience", "Patience", 1, 20]] as const)
          .map(([name, label, min, max]) => <label key={name}>{label} <input className={input} name={name} type="number"
            placeholder="Default" min={min} max={max} step={name === "learning_rate" ? "any" : 1} /></label>)}
      </div>
      <label><input type="checkbox" name="tune-learning-rate" /> Run a short validation-only HAKA learning-rate search</label>
      {ids.length > 0 && !common.length && <p>Map equivalent columns in Dataset Explorer to combine the selected sources.</p>}
      <button className="rs-btn-primary px-3 py-2" disabled={busy || !ids.length || (common.length > 0 && !features.length)}>Start training</button>
    </form>
    {jobs.filter((job) => !["batch_shap", "vehicle_damage_resnet18"].includes(job.model_type)).map((job) => {
      const last = job.epoch_history.at(-1);
      const elapsed = job.started_at ? Math.max(0, (Date.parse(job.completed_at ?? new Date().toISOString()) - Date.parse(job.started_at + (job.started_at.endsWith("Z") || job.started_at.includes("+") ? "" : "Z"))) / 1000) : null;
      return <section className="rs-card space-y-2 p-4" key={job.id}>
        <h2>{job.model_type} · <StatusBadge status={job.status} /> · {Math.round(job.progress * 100)}%</h2>
        {elapsed !== null && Number.isFinite(elapsed) && <p>Elapsed {Math.round(elapsed)} seconds</p>}
        {last && <p>Epoch {last.epoch} · Train loss {last.train_loss} · Validation loss {last.val_loss} · Validation macro F1 {last.val_macro_f1}</p>}
        {job.error_message && <ErrorAlert message={job.error_message} />}
        {last && <div className="h-48"><ResponsiveContainer><LineChart data={job.epoch_history.filter((row) => row.model_type === last.model_type)}>
          <XAxis dataKey="epoch" /><YAxis /><Tooltip /><Line dataKey="train_loss" stroke="#38bdf8" /><Line dataKey="val_loss" stroke="#fb923c" />
        </LineChart></ResponsiveContainer></div>}
        <details><summary>Class counts and logs</summary><pre className="max-h-60 overflow-auto whitespace-pre-wrap">
          {JSON.stringify(job.configuration.data_validation ?? {}, null, 2)}{"\n"}{job.logs.join("\n")}
        </pre></details>
        {["RUNNING", "QUEUED"].includes(job.status) && <button type="button" onClick={() => void act(() => apiRequest(`/training/${job.id}/cancel`, { method: "POST" }))}>Cancel</button>}
        {user?.role === "ADMIN" && ["FAILED", "CANCELLED"].includes(job.status) && <button type="button" onClick={() => void act(() => apiRequest(`/training/${job.id}/retry`, { method: "POST" }))}>Retry</button>}
      </section>;
    })}
  </div>;
}
