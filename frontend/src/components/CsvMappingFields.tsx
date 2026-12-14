import { useEffect, useState } from "react";
import { apiRequest } from "../lib/api";

export interface CsvMapping {
  aliases: Record<string, string>;
  categories: Record<string, Record<string, string>>;
  scales: Record<string, number>;
  labels: Record<string, string>;
  target: string | null;
  confirmed_injury_semantics: boolean;
}
interface Column { name: string; values: string[]; distinct: number }
const aliases: Record<string, string> = {
  weather: "weather_conditions", weather_condition: "weather_conditions", vehicles: "number_of_vehicles_involved",
  vehicles_involved: "number_of_vehicles_involved", lighting: "light_conditions", speed: "speed_kmh",
};
const canonical = [...new Set(Object.values(aliases)), "surface", "road_type", "lanes", "traffic_signal", "hour"];
const normalize = (name: string) => name.trim().toLowerCase().replaceAll(/[^a-z0-9]+/g, "_");

export function readMapping(form: HTMLFormElement): CsvMapping {
  const data = new FormData(form);
  const json = (name: string) => JSON.parse(String(data.get(name) || "{}"));
  const entries = (prefix: string) => Object.fromEntries([...data.entries()]
    .filter(([key, value]) => key.startsWith(prefix) && value).map(([key, value]) => [key.slice(prefix.length), String(value)]));
  const target = String(data.get("target") || "").trim() || null;
  const mappedAliases = { ...entries("alias:"), ...json("aliases") };
  if (target) delete mappedAliases[target];
  return {
    aliases: mappedAliases, categories: json("categories"),
    scales: { ...Object.fromEntries(Object.entries(entries("scale:")).map(([key, value]) => [mappedAliases[key] || key.toLowerCase(), Number(value)])), ...json("scales") },
    labels: { ...entries("label:"), ...json("labels") }, target, confirmed_injury_semantics: data.has("injury-semantics"),
  };
}

export function CsvMappingFields({ file, modelFeatures = [] }: { file?: File | null; modelFeatures?: string[] }) {
  const [target, setTarget] = useState("");
  const [columns, setColumns] = useState<Column[]>([]);
  const [colFilter, setColFilter] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    setColumns([]); setTarget(""); setColFilter(""); setError("");
    if (!file) return;
    let current = true;
    const body = new FormData(); body.append("file", file);
    void apiRequest<{ columns: Column[] }>("/datasets/inspect-upload", { method: "POST", body }).then(({ columns }) => {
      if (!current) return;
      setColumns(columns);
      setTarget(columns.find((column) => ["accident_severity", "severity", "injury_severity", "target"].includes(normalize(column.name)))?.name ?? "");
    }).catch((failure: Error) => { if (current) setError(failure.message); });
    return () => { current = false; };
  }, [file]);

  return <details className="space-y-2" open={columns.length > 0 ? true : undefined}>
    <summary>CSV mapping</summary>
    {error && <p role="alert">{error}</p>}
    <label className="block">Injury target column {columns.length ? <select name="target" className="bg-slate-950 p-2" value={target} onChange={(e) => setTarget(e.target.value)}>
      <option value="">No explicit target</option>{columns.map(({ name }) => <option key={name}>{name}</option>)}
    </select> : <input name="target" value={target} onChange={(e) => setTarget(e.target.value)} className="bg-slate-950 p-2" />}</label>
    {columns.length > 25 && (
      <label className="block text-xs text-slate-300">
        Filter {columns.length} columns{" "}
        <input
          type="search"
          value={colFilter}
          onChange={(e) => setColFilter(e.target.value)}
          placeholder="Search column name..."
          className="ml-2 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs"
        />
      </label>
    )}
    {(() => {
      const mappable = columns.filter(
        ({ name }) => name !== target && (!colFilter || name.toLowerCase().includes(colFilter.toLowerCase()))
      );
      const visibleCols = mappable.slice(0, 50);
      return (
        <>
          {mappable.length > 50 && (
            <p className="text-[11px] text-slate-400">
              Showing 50 of {mappable.length} matching columns. Use the filter above to locate specific columns.
            </p>
          )}
          {visibleCols.map(({ name }) => <div className="flex flex-wrap gap-2" key={name}>
            <label>{name} → <input name={`alias:${name}`} list="roadsafe-features" defaultValue={aliases[normalize(name)] || ""}
              className="bg-slate-950 p-1" placeholder="Keep original name" /></label>
            <label>Unit factor <input className="w-28 bg-slate-950 p-1" type="number" step="any" min="0.00000001" name={`scale:${name}`} placeholder="1" /></label>
          </div>)}
        </>
      );
    })()}
    <datalist id="roadsafe-features">{[...new Set([...canonical, ...modelFeatures])].map((name) => <option key={name} value={name} />)}</datalist>
    {target && <>
      {columns.find(({ name }) => name === target)?.values.map((value) => <label className="mr-2 inline-block" key={`${target}:${value}`}>{value} →
        <select name={`label:${value}`} className="bg-slate-950 p-1"><option value="">Use documented label</option>
          {["Minor", "Serious", "Fatal"].map((label) => <option key={label}>{label}</option>)}</select>
      </label>)}
      <label className="block"><input type="checkbox" name="injury-semantics" required /> Confirm compatible Minor, Serious and Fatal injury definitions and review column names and units.</label>
    </>}
    <details><summary>Expert mapping overrides</summary>
      {([["aliases", "Column aliases"], ["categories", "Category aliases"], ["scales", "Unit multipliers"], ["labels", "Label aliases"]] as const)
        .map(([field, label]) => <label className="block" key={field}>{label}
          <textarea name={field} className="w-full bg-slate-950 p-2" placeholder="{}" /></label>)}
    </details>
  </details>;
}
