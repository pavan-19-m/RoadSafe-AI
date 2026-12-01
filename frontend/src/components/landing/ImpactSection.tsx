const CAPABILITIES = [
  "Data Management",
  "Exploratory Analysis",
  "Model Training",
  "Severity Prediction",
  "Model Comparison",
  "SHAP Explainability",
  "CNN Image Analysis",
  "Grad-CAM",
  "Dataset Validation",
  "Reports",
];

const IMPACT_GOALS = [
  "Explore accident severity patterns across environmental and road attributes.",
  "Compare linear, boosted-tree, KAN, and HAKA models on identical splits.",
  "Analyze road surface hazard imagery with a separate CNN vision pipeline.",
  "Improve interpretability with SHAP and Grad-CAM while documenting limitations.",
];

export function ImpactSection() {
  return (
    <section id="capabilities" className="border-t border-zinc-900 bg-zinc-950 py-24">
      <div className="mx-auto max-w-7xl space-y-20 px-4 lg:px-8">
        <div>
          <div className="text-xs font-semibold tracking-[0.2em] uppercase text-red-500">
            07 / System Capabilities
          </div>
          <h2 className="mt-3 text-3xl font-bold tracking-tight text-white sm:text-4xl">
            Full-stack operational modules.
          </h2>
          <div className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {CAPABILITIES.map((cap, idx) => (
              <div key={cap} className="rounded-md border border-zinc-800 bg-zinc-900/40 px-4 py-3.5">
                <div className="font-mono text-[10px] text-zinc-500">0{idx + 1 < 10 ? `0${idx + 1}` : idx + 1}</div>
                <div className="mt-1 text-xs font-semibold text-zinc-100">{cap}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="grid gap-10 rounded-lg border border-zinc-800 bg-zinc-900/30 p-8 lg:grid-cols-12">
          <div className="lg:col-span-5">
            <div className="text-xs font-semibold tracking-[0.2em] uppercase text-red-500">
              08 / Project Impact
            </div>
            <h2 className="mt-3 text-3xl font-bold tracking-tight text-white">
              Turning analysis into understanding.
            </h2>
          </div>
          <ul className="space-y-3 text-sm text-zinc-300 lg:col-span-7">
            {IMPACT_GOALS.map((g) => (
              <li key={g} className="flex items-start gap-3">
                <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-red-600" />
                <span>{g}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </section>
  );
}
