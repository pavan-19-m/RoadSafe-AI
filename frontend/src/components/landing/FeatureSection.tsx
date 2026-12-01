import { motion } from "framer-motion";
import { Activity, Brain, Camera, Eye } from "lucide-react";

const FEATURES = [
  {
    code: "FEATURE 01 // SEVERITY PREDICTION",
    title: "Predict Accident Severity",
    desc: "Analyze accident-related features using trained machine-learning models to classify severity into Minor, Serious or Fatal.",
    visual: "Tabular Inputs -> ColumnTransformer -> 3-Class Probabilities",
    icon: <Activity className="h-5 w-5 text-red-500" />,
  },
  {
    code: "FEATURE 02 // HYBRID AI",
    title: "A Hybrid Approach to Learning",
    desc: "RoadSafe investigates a proposed HAKA architecture combining Autoencoder-based representation learning, Attention and Kolmogorov-Arnold Network-based nonlinear classification.",
    visual: "Input -> Encoder -> Latent z -> Attention -> KAN -> Severity",
    icon: <Brain className="h-5 w-5 text-red-500" />,
  },
  {
    code: "FEATURE 03 // IMAGE ANALYSIS",
    title: "See Beyond the Image",
    desc: "Analyze supported road and accident image characteristics using a dedicated convolutional computer vision pipeline.",
    visual: "Road Surface Image -> 4-Layer CNN -> Hazard Classification",
    icon: <Camera className="h-5 w-5 text-red-500" />,
  },
  {
    code: "FEATURE 04 // GRAD-CAM",
    title: "Visualize AI Attention",
    desc: "Use Grad-CAM to highlight spatial image regions influencing a trained CNN's prediction on convolutional layer conv4.",
    visual: "conv4 Activations + Class Gradients -> Spatial Overlay",
    icon: <Eye className="h-5 w-5 text-red-500" />,
  },
];

export function FeatureSection() {
  return (
    <section id="platform" className="border-t border-zinc-900 bg-zinc-950 py-24">
      <div className="mx-auto max-w-7xl px-4 lg:px-8">
        <div className="text-xs font-semibold tracking-[0.2em] uppercase text-red-500">
          02 / Capabilities
        </div>
        <h2 className="mt-3 text-3xl font-bold tracking-tight text-white sm:text-4xl">
          From accident data to intelligent analysis.
        </h2>

        <div className="mt-12 grid gap-6 md:grid-cols-2">
          {FEATURES.map((f, idx) => (
            <motion.div
              key={f.code}
              initial={{ opacity: 0, y: 16 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.45, delay: idx * 0.08 }}
              className="group rounded-lg border border-zinc-800/90 bg-zinc-900/50 p-6 transition-colors hover:border-zinc-700"
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-[10px] tracking-widest text-zinc-500">{f.code}</span>
                {f.icon}
              </div>
              <h3 className="mt-4 text-xl font-semibold text-white">{f.title}</h3>
              <p className="mt-2.5 text-sm leading-relaxed text-zinc-400">{f.desc}</p>
              <div className="mt-5 rounded border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-[11px] text-zinc-300">
                {f.visual}
              </div>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  );
}
