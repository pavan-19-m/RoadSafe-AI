import React, { Suspense, lazy, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { ArrowRight, ChevronDown } from "lucide-react";

const LazyRoadScene = lazy(() =>
  import("../../scenes/RoadScene").then((m) => ({ default: m.RoadScene }))
);

class SceneErrorBoundary extends React.Component<
  { children: React.ReactNode; fallback: React.ReactNode },
  { hasError: boolean }
> {
  constructor(props: { children: React.ReactNode; fallback: React.ReactNode }) {
    super(props);
    this.state = { hasError: false };
  }
  static getDerivedStateFromError() {
    return { hasError: true };
  }
  render() {
    if (this.state.hasError) return this.props.fallback;
    return this.props.children;
  }
}

function HeroFallback() {
  return (
    <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_70%_55%,rgba(220,38,38,0.16),transparent_55%),linear-gradient(180deg,#09090b_0%,#111113_60%,#09090b_100%)]">
      <div className="absolute inset-x-0 bottom-0 h-44 bg-[linear-gradient(to_top,#09090b,transparent)]" />
    </div>
  );
}

export function HeroSection() {
  const [canRender3D, setCanRender3D] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(mq.matches);
    const hasWebGL = (() => {
      try {
        const c = document.createElement("canvas");
        return !!(c.getContext("webgl2") || c.getContext("webgl"));
      } catch {
        return false;
      }
    })();
    setCanRender3D(hasWebGL);
  }, []);

  return (
    <section className="relative flex min-h-screen items-center overflow-hidden bg-zinc-950 pt-16">
      <div className="absolute inset-0 z-0">
        {canRender3D ? (
          <SceneErrorBoundary fallback={<HeroFallback />}>
            <Suspense fallback={<HeroFallback />}>
              <LazyRoadScene reducedMotion={reducedMotion} />
            </Suspense>
          </SceneErrorBoundary>
        ) : (
          <HeroFallback />
        )}
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-r from-zinc-950 via-zinc-950/75 to-transparent" />
        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-32 bg-gradient-to-t from-zinc-950 to-transparent" />
      </div>

      {/* Minimal HUD telemetry framing */}
      <div className="pointer-events-none absolute right-6 top-24 z-10 hidden border border-zinc-800/80 bg-zinc-950/70 px-3 py-2 font-mono text-[10px] tracking-widest text-zinc-400 lg:block">
        <div>ARCHITECTURE // HAKA + KAN + CNN</div>
        <div className="mt-1 text-red-500">XAI // SHAP + GRAD-CAM CONV4</div>
      </div>

      <div className="relative z-10 mx-auto w-full max-w-7xl px-4 py-20 lg:px-8">
        <motion.div
          initial={reducedMotion ? false : { opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, ease: "easeOut" }}
          className="max-w-2xl"
        >
          <div className="inline-flex items-center gap-2 border-l-2 border-red-600 pl-3 text-[11px] font-semibold tracking-[0.22em] uppercase text-zinc-400">
            ROADSAFE AI / INTELLIGENT ROAD SAFETY
          </div>

          <h1 className="mt-6 text-4xl font-bold leading-[1.06] tracking-tight text-white sm:text-6xl">
            Understanding Accidents.{" "}
            <span className="text-red-500">Predicting Severity.</span>{" "}
            Visualizing What Matters.
          </h1>

          <p className="mt-6 max-w-xl text-base leading-relaxed text-zinc-400 sm:text-lg">
            An AI-powered platform combining accident data analytics, hybrid machine learning and computer vision
            to analyze road incidents and understand accident severity.
          </p>

          <div className="mt-9 flex flex-wrap items-center gap-3.5">
            <Link
              to="/dashboard"
              className="inline-flex items-center gap-2 rounded-md bg-red-600 px-6 py-3 text-sm font-semibold text-white transition-colors hover:bg-red-500 focus:outline-none focus:ring-2 focus:ring-red-500"
            >
              Explore RoadSafe <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/images"
              className="inline-flex items-center gap-2 rounded-md border border-zinc-700 bg-zinc-900/80 px-5 py-3 text-sm font-medium text-zinc-100 transition-colors hover:border-zinc-500 hover:bg-zinc-900"
            >
              Analyze an Accident
            </Link>
            <Link
              to="/research"
              className="px-3 py-3 text-sm font-medium text-zinc-400 transition-colors hover:text-white"
            >
              Explore the Research
            </Link>
          </div>
        </motion.div>
      </div>

      <a
        href="#problem"
        aria-label="Scroll to problem section"
        className="absolute bottom-6 left-1/2 z-10 -translate-x-1/2 text-zinc-500 transition-colors hover:text-zinc-200"
      >
        <ChevronDown className="h-5 w-5 animate-bounce" />
      </a>
    </section>
  );
}
