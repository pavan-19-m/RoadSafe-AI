import { useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight } from "lucide-react";

export function GradCAMShowcase() {
  const [splitPct, setSplitPct] = useState(50);

  return (
    <section className="border-t border-zinc-900 bg-zinc-950 py-24">
      <div className="mx-auto max-w-7xl px-4 lg:px-8">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div>
            <div className="text-xs font-semibold tracking-[0.2em] uppercase text-red-500">
              04 / Visual Explainability
            </div>
            <h2 className="mt-3 text-3xl font-bold tracking-tight text-white sm:text-4xl">
              See what the model sees.
            </h2>
            <p className="mt-2 max-w-xl text-sm text-zinc-400">
              Visual explanations reveal the spatial image regions influencing the CNN&apos;s prediction.
              Drag the comparison slider to inspect the original road surface against its Grad-CAM overlay.
            </p>
          </div>
          <Link
            to="/images"
            className="inline-flex w-fit items-center gap-2 rounded-md border border-zinc-700 bg-zinc-900 px-4 py-2 text-xs font-semibold text-white transition-colors hover:border-red-600"
          >
            Explore Image Analysis <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        <div className="mt-10 grid gap-8 lg:grid-cols-12 lg:items-center">
          <div className="lg:col-span-8">
            <div className="relative h-80 w-full overflow-hidden rounded-lg border border-zinc-800 bg-zinc-900 sm:h-[420px]">
              {/* Base: Grad-CAM Overlay */}
              <img
                src="/samples/pothole_gradcam_overlay.png"
                alt="Road surface Grad-CAM overlay from RoadHazardCNN conv4"
                className="h-full w-full object-cover"
              />
              {/* Clipped Top: Original Image */}
              <div
                className="absolute inset-0 overflow-hidden"
                style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
              >
                <img
                  src="/samples/pothole_original.png"
                  alt="Original road surface sample"
                  className="h-full w-full object-cover"
                />
              </div>

              {/* Divider handle */}
              <div
                className="pointer-events-none absolute inset-y-0 w-0.5 bg-red-500"
                style={{ left: `${splitPct}%` }}
              >
                <div className="absolute top-1/2 -left-3 -translate-y-1/2 rounded-full border border-red-500 bg-zinc-950 px-1.5 py-0.5 font-mono text-[10px] text-white">
                  &lt;&gt;
                </div>
              </div>

              <span className="absolute left-3 top-3 rounded bg-zinc-950/85 px-2.5 py-1 font-mono text-[10px] text-zinc-200">
                ORIGINAL
              </span>
              <span className="absolute right-3 top-3 rounded bg-zinc-950/85 px-2.5 py-1 font-mono text-[10px] text-red-400">
                GRAD-CAM OVERLAY
              </span>
            </div>

            <div className="mt-3 flex items-center gap-3">
              <label htmlFor="gradcam-slider" className="font-mono text-[11px] text-zinc-400">
                COMPARE
              </label>
              <input
                id="gradcam-slider"
                type="range"
                min={0}
                max={100}
                value={splitPct}
                onChange={(e) => setSplitPct(Number(e.target.value))}
                className="w-full accent-red-600"
              />
            </div>
          </div>

          <div className="space-y-4 rounded-lg border border-zinc-800 bg-zinc-900/50 p-6 lg:col-span-4">
            <div className="font-mono text-[10px] tracking-widest uppercase text-zinc-500">
              ILLUSTRATIVE MODEL SAMPLE
            </div>
            <div>
              <div className="text-xs text-zinc-400">Predicted Class</div>
              <div className="mt-0.5 text-lg font-bold text-red-500">Pothole (89.61%)</div>
            </div>
            <div>
              <div className="text-xs text-zinc-400">Model &amp; Target Layer</div>
              <div className="mt-0.5 text-sm font-medium text-zinc-200">RoadHazardCNN v2 (conv4)</div>
            </div>
            <div>
              <div className="text-xs text-zinc-400">Explanation</div>
              <p className="mt-1 text-xs leading-relaxed text-zinc-300">
                Warm jet-colormap regions indicate spatial activations in convolutional layer `conv4` that positively
                contributed to the Pothole class score.
              </p>
            </div>
            <div className="border-t border-zinc-800 pt-3 text-[11px] text-zinc-500">
              Limitations: Grad-CAM explains the image CNN only (not tabular HAKA) and highlights model sensitivity,
              not causal proof.
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
