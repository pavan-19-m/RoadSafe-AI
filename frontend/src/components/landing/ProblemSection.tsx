import { motion } from "framer-motion";

export function ProblemSection() {
  return (
    <section id="problem" className="border-t border-zinc-900 bg-zinc-950 py-24 lg:py-32">
      <div className="mx-auto max-w-7xl px-4 lg:px-8">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: "-80px" }}
          transition={{ duration: 0.6 }}
          className="grid gap-12 lg:grid-cols-12 lg:items-end"
        >
          <div className="lg:col-span-7">
            <div className="text-xs font-semibold tracking-[0.2em] uppercase text-red-500">
              01 / The Problem
            </div>
            <h2 className="mt-4 text-3xl font-bold leading-tight tracking-tight text-white sm:text-5xl">
              Road incidents are complex.
              <br />
              Understanding them shouldn&apos;t be.
            </h2>
          </div>

          <div className="space-y-5 text-sm leading-relaxed text-zinc-400 lg:col-span-5 sm:text-base">
            <p>
              Road accident analysis involves multiple contributing conditions, including road characteristics,
              environmental factors, traffic conditions and vehicle-related information.
            </p>
            <p>
              Traditional analysis may struggle to communicate complex patterns and visual evidence in an
              accessible way. RoadSafe combines data-driven prediction with visual analysis and explainable
              AI to help explore these patterns.
            </p>
            <p className="border-l border-zinc-800 pl-4 text-xs text-zinc-500">
              Context: According to the Ministry of Road Transport and Highways (MoRTH) Road Accidents in India
              report, 480,583 road accidents and 172,890 fatalities were recorded in 2023.
            </p>
          </div>
        </motion.div>
      </div>
    </section>
  );
}
