import { useQuery } from "@tanstack/react-query";

interface PublicModelMetrics {
  name: string;
  version: number;
  accuracy?: number;
  macro_f1?: number;
  weighted_f1?: number;
}

const MODELS = [
  {
    code: "MODEL 01",
    key: "logistic_regression",
    name: "Logistic Regression",
    desc: "A baseline model providing a reference point for multiclass accident severity prediction.",
  },
  {
    code: "MODEL 02",
    key: "gradient_boosting",
    name: "Gradient Boosting",
    desc: "A model capable of learning nonlinear patterns and interactions within structured accident data.",
  },
  {
    code: "MODEL 03",
    key: "standalone_kan",
    name: "KAN",
    desc: "Kolmogorov-Arnold Network with learnable nonlinear functions for modeling complex feature relationships.",
  },
  {
    code: "MODEL 04",
    key: "haka",
    name: "HAKA",
    desc: "Our proposed hybrid architecture combining Autoencoder representation learning, Attention and KAN-based classification.",
    featured: true,
  },
];

export function ModelSection() {
  const { data } = useQuery({
    queryKey: ["public-benchmark"],
    queryFn: async () => {
      const res = await fetch("/api/v1/public/benchmark");
      if (!res.ok) return { models: {} as Record<string, PublicModelMetrics> };
      return res.json() as Promise<{ models: Record<string, PublicModelMetrics> }>;
    },
    retry: false,
  });

  return (
    <section className="border-t border-zinc-900 bg-zinc-950 py-24">
      <div className="mx-auto max-w-7xl px-4 lg:px-8">
        <div className="text-xs font-semibold tracking-[0.2em] uppercase text-red-500">
          05 / Model Ecosystem
        </div>
        <h2 className="mt-3 text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Four models. One comparative study.
        </h2>

        <div className="mt-12 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          {MODELS.map((m) => {
            const live = data?.models?.[m.key];
            return (
              <div
                key={m.key}
                className={`flex flex-col justify-between rounded-lg border p-6 ${
                  m.featured
                    ? "border-red-600/60 bg-zinc-900/80"
                    : "border-zinc-800 bg-zinc-900/40"
                }`}
              >
                <div>
                  <div className="flex items-center justify-between font-mono text-[10px] tracking-widest">
                    <span className={m.featured ? "text-red-500" : "text-zinc-500"}>{m.code}</span>
                    {live && <span className="text-zinc-500">v{live.version}</span>}
                  </div>
                  <h3 className="mt-3 text-lg font-semibold text-white">{m.name}</h3>
                  <p className="mt-2 text-xs leading-relaxed text-zinc-400">{m.desc}</p>
                </div>

                <div className="mt-6 border-t border-zinc-800 pt-4 font-mono text-xs">
                  {live && live.macro_f1 != null ? (
                    <div className="flex items-center justify-between">
                      <span className="text-zinc-400">Macro-F1: <strong className="text-white">{live.macro_f1.toFixed(4)}</strong></span>
                      <span className="text-zinc-400">Acc: <strong className="text-white">{((live.accuracy ?? 0) * 100).toFixed(1)}%</strong></span>
                    </div>
                  ) : (
                    <span className="text-zinc-500">Awaiting verified evaluation</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
