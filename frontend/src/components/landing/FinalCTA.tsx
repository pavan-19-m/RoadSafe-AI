import { Link } from "react-router-dom";
import { ArrowRight } from "lucide-react";

export function FinalCTA() {
  return (
    <section className="border-t border-zinc-900 bg-[radial-gradient(ellipse_at_center,rgba(220,38,38,0.12),transparent_65%)] bg-zinc-950 py-24 text-center">
      <div className="mx-auto max-w-3xl px-4 lg:px-8">
        <h2 className="text-3xl font-bold tracking-tight text-white sm:text-5xl">
          Make every insight count.
        </h2>
        <p className="mt-4 text-sm text-zinc-400 sm:text-base">
          Explore road safety through data, predictive modeling and explainable computer vision.
        </p>
        <div className="mt-8 flex flex-wrap justify-center gap-4">
          <Link
            to="/dashboard"
            className="inline-flex items-center gap-2 rounded-md bg-red-600 px-6 py-3 text-sm font-semibold text-white transition-colors hover:bg-red-500"
          >
            Launch RoadSafe <ArrowRight className="h-4 w-4" />
          </Link>
          <Link
            to="/research"
            className="rounded-md border border-zinc-700 bg-zinc-900 px-6 py-3 text-sm font-medium text-zinc-200 transition-colors hover:border-zinc-500"
          >
            Explore Research
          </Link>
        </div>
      </div>
    </section>
  );
}
