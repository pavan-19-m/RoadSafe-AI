import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  BarChart3,
  BookOpen,
  Brain,
  Camera,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

const CAPABILITIES = [
  {
    title: "Accident Severity Prediction",
    desc: "Classifies tabular road incident records into Minor, Serious, and Fatal using strict leakage-free preprocessing.",
    icon: <Activity className="h-5 w-5 text-teal-400" />,
  },
  {
    title: "HAKA Hybrid Architecture",
    desc: "Combines an Autoencoder latent bottleneck, feature-wise Latent Attention, and Kolmogorov-Arnold Network layers.",
    icon: <Brain className="h-5 w-5 text-teal-400" />,
  },
  {
    title: "Standalone KAN",
    desc: "Implements learnable Cox-de Boor B-spline univariate edge functions rather than fixed MLP activations.",
    icon: <Layers className="h-5 w-5 text-teal-400" />,
  },
  {
    title: "CNN Image Analysis",
    desc: "Dedicated 4-layer convolutional network trained separately on verified road surface hazard imagery (Plain vs Pothole).",
    icon: <Camera className="h-5 w-5 text-teal-400" />,
  },
  {
    title: "Grad-CAM Visual Explanation",
    desc: "Captures spatial activations and gradients from conv4 to overlay class-discriminative heatmaps onto images.",
    icon: <Sparkles className="h-5 w-5 text-teal-400" />,
  },
  {
    title: "SHAP Explainability",
    desc: "Computes global and local feature attributions via LinearExplainer, TreeExplainer, and KernelExplainer.",
    icon: <BarChart3 className="h-5 w-5 text-teal-400" />,
  },
  {
    title: "Dataset Analytics & Quality",
    desc: "Automated duplicate detection, missingness profiling, SHA-256 integrity hashing, and severity cross-tabulation.",
    icon: <Database className="h-5 w-5 text-teal-400" />,
  },
  {
    title: "Model Registry & Evaluation",
    desc: "Versioned artifact tracking and untouched held-out test benchmarking using Macro-F1, Weighted-F1, and confusion matrices.",
    icon: <ShieldCheck className="h-5 w-5 text-teal-400" />,
  },
];

const PIPELINE_STEPS = [
  "Accident Data / Image",
  "Data Processing",
  "AI Model",
  "Prediction",
  "Explainability",
  "Structured Results",
];

const MODELS = [
  {
    name: "Logistic Regression",
    role: "Interpretable Linear Baseline",
    desc: "Balanced multiclass linear classifier establishing a reproducible lower-bound reference on standardized tabular features.",
  },
  {
    name: "Gradient Boosting (HistGBM)",
    role: "Tree-Based Ensemble Benchmark",
    desc: "Histogram-based gradient boosted trees capturing non-linear feature interactions with class-balanced weighting.",
  },
  {
    name: "Standalone KAN",
    role: "Spline-Based Neural Architecture",
    desc: "Kolmogorov-Arnold Network with learnable Cox-de Boor B-spline activations on edges for structured tabular modeling.",
  },
  {
    name: "Proposed HAKA",
    role: "Hybrid Attention-KAN-Autoencoder",
    desc: "Jointly optimizes classification cross-entropy and autoencoder reconstruction loss with latent feature attention.",
  },
];

const TECH_STACK = [
  "React 19 + TypeScript",
  "Vite + Tailwind CSS",
  "Recharts + TanStack Query",
  "FastAPI + Pydantic v2",
  "PyTorch + Scikit-learn",
  "SHAP + Grad-CAM",
  "SQLAlchemy + Alembic",
  "PostgreSQL / SQLite",
  "Celery + Redis",
  "MinIO / S3 Storage",
  "Docker + Nginx",
  "Prometheus + GitHub Actions",
];

export function LandingPage() {
  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Navigation */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 lg:px-6">
          <Link to="/" className="flex items-center gap-2.5">
            <Brain className="h-6 w-6 text-teal-400" />
            <span className="text-base font-semibold tracking-tight text-slate-100">RoadSafe AI</span>
          </Link>

          <nav className="hidden items-center gap-6 text-sm text-slate-300 md:flex">
            <a href="#home" className="hover:text-teal-300">Home</a>
            <a href="#about" className="hover:text-teal-300">About</a>
            <a href="#technology" className="hover:text-teal-300">Technology</a>
            <Link to="/research" className="hover:text-teal-300">Research</Link>
            <a href="#contact" className="hover:text-teal-300">About Project</a>
          </nav>

          <div className="flex items-center gap-3">
            <Link
              to="/login"
              className="rounded-lg border border-slate-700 px-3.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              Sign In
            </Link>
            <Link
              to="/dashboard"
              className="rounded-lg bg-teal-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-teal-500"
            >
              Access Dashboard
            </Link>
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section id="home" className="border-b border-slate-800/80 bg-gradient-to-b from-slate-900/70 to-slate-950 py-20">
        <div className="mx-auto max-w-7xl px-4 lg:px-6">
          <div className="max-w-3xl">
            <div className="inline-flex items-center gap-2 rounded-full border border-teal-500/30 bg-teal-500/10 px-3 py-1 text-xs font-medium text-teal-300">
              <Cpu className="h-3.5 w-3.5" />
              HAKA Tabular Modeling &amp; Grad-CAM Visual Analysis
            </div>
            <h1 className="mt-5 text-3xl font-bold tracking-tight text-slate-100 sm:text-5xl">
              Understanding Road Accidents Through Artificial Intelligence
            </h1>
            <p className="mt-4 text-base leading-relaxed text-slate-300 sm:text-lg">
              A research-driven AI platform for accident severity prediction, road incident image analysis,
              model explainability and data-driven road safety insights.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-teal-500"
              >
                Explore the Platform <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                to="/images"
                className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-5 py-2.5 text-sm font-medium text-slate-200 hover:bg-slate-800"
              >
                <Camera className="h-4 w-4 text-teal-400" />
                Analyze an Accident Image
              </Link>
              <Link
                to="/research"
                className="inline-flex items-center gap-2 rounded-lg border border-slate-700 px-5 py-2.5 text-sm font-medium text-slate-300 hover:bg-slate-900"
              >
                <BookOpen className="h-4 w-4 text-teal-400" />
                View Research
              </Link>
            </div>
          </div>
        </div>
      </section>

      {/* Problem Section */}
      <section id="about" className="border-b border-slate-800/80 py-16">
        <div className="mx-auto max-w-7xl px-4 lg:px-6">
          <h2 className="text-2xl font-semibold text-slate-100">The Road Safety Modeling Challenge</h2>
          <p className="mt-2 max-w-3xl text-sm text-slate-400">
            According to the Ministry of Road Transport and Highways (MoRTH) annual Road Accidents in India reports,
            over 480,000 road crashes and 172,000 fatalities were recorded in 2023 alone. Analyzing heterogeneous
            accident factors requires rigorous, transparent modeling.
          </p>
          <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {[
              "Accident records span complex temporal, environmental, road-geometry, and vehicle attributes with severe class imbalance.",
              "Road surface and incident imagery provide complementary visual evidence that structured tabular logs do not capture.",
              "Traditional black-box classifiers lack interactive visual (Grad-CAM) and feature-level (SHAP) explanations needed for auditability.",
            ].map((text, idx) => (
              <div key={idx} className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 text-sm text-slate-300">
                <CheckCircle2 className="mb-3 h-5 w-5 text-teal-400" />
                {text}
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Capabilities */}
      <section className="border-b border-slate-800/80 py-16">
        <div className="mx-auto max-w-7xl px-4 lg:px-6">
          <h2 className="text-2xl font-semibold text-slate-100">RoadSafe AI Capabilities</h2>
          <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {CAPABILITIES.map((c) => (
              <div key={c.title} className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                <div className="mb-3">{c.icon}</div>
                <h3 className="text-sm font-semibold text-slate-100">{c.title}</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{c.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* How It Works */}
      <section className="border-b border-slate-800/80 bg-slate-900/30 py-16">
        <div className="mx-auto max-w-7xl px-4 lg:px-6">
          <h2 className="text-2xl font-semibold text-slate-100">How RoadSafe AI Works</h2>
          <div className="mt-8 grid gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {PIPELINE_STEPS.map((step, i) => (
              <div key={step} className="rounded-xl border border-slate-800 bg-slate-900 p-4 text-center">
                <div className="text-[11px] font-semibold text-teal-400">STEP 0{i + 1}</div>
                <div className="mt-1.5 text-xs font-medium text-slate-100">{step}</div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Models Section */}
      <section className="border-b border-slate-800/80 py-16">
        <div className="mx-auto max-w-7xl px-4 lg:px-6">
          <h2 className="text-2xl font-semibold text-slate-100">Four-Model Tabular Benchmark</h2>
          <p className="mt-2 text-sm text-slate-400">
            All four models train on the exact same stratified split with leakage columns removed and preprocessing fit strictly on training data.
          </p>
          <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {MODELS.map((m) => (
              <div key={m.name} className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-teal-400">{m.role}</div>
                <h3 className="mt-1.5 text-base font-semibold text-slate-100">{m.name}</h3>
                <p className="mt-2 text-xs leading-relaxed text-slate-400">{m.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Image Analysis & Research Preview */}
      <section className="border-b border-slate-800/80 py-16">
        <div className="mx-auto grid max-w-7xl gap-8 px-4 lg:grid-cols-2 lg:px-6">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6">
            <h2 className="text-xl font-semibold text-slate-100">Road Hazard Image Analysis &amp; Grad-CAM</h2>
            <p className="mt-2 text-sm text-slate-400">
              Upload single or batch road surface images for CNN classification (Plain vs Pothole), receive a structured
              9-section observation report, and inspect genuine Grad-CAM spatial overlays from layer conv4.
            </p>
            <Link to="/images" className="mt-4 inline-flex items-center gap-1.5 text-xs font-semibold text-teal-400 hover:text-teal-300">
              Open Image Analysis Workspace <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6">
            <h2 className="text-xl font-semibold text-slate-100">Peer-Reviewed Research Foundation</h2>
            <p className="mt-2 text-sm text-slate-400">
              Grounded in verified literature across Kolmogorov-Arnold Networks (Liu et al., 2024), Grad-CAM (Selvaraju et al., 2017),
              SHAP (Lundberg &amp; Lee, 2017), TabNet, and Addis Ababa RTA severity studies.
            </p>
            <Link to="/research" className="mt-4 inline-flex items-center gap-1.5 text-xs font-semibold text-teal-400 hover:text-teal-300">
              Explore Literature Review &amp; HAKA Justification <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      </section>

      {/* Technology Section */}
      <section id="technology" className="border-b border-slate-800/80 py-16">
        <div className="mx-auto max-w-7xl px-4 lg:px-6">
          <h2 className="text-2xl font-semibold text-slate-100">Verified Implementation Stack</h2>
          <div className="mt-6 flex flex-wrap gap-2.5">
            {TECH_STACK.map((t) => (
              <span key={t} className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-300">
                {t}
              </span>
            ))}
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer id="contact" className="bg-slate-950 py-10 text-xs text-slate-400">
        <div className="mx-auto flex max-w-7xl flex-col justify-between gap-6 px-4 sm:flex-row lg:px-6">
          <div>
            <div className="font-semibold text-slate-200">RoadSafe AI</div>
            <p className="mt-1">
              Intelligent Road Accident Severity Prediction and Visual Analysis System (HAKA Research Prototype).
            </p>
            <p className="mt-2 max-w-lg text-slate-500">
              Disclaimer: Academic research and decision-support prototype only. Does not prevent accidents,
              replace emergency services, or guarantee real-world outcomes.
            </p>
          </div>
          <div className="flex gap-6">
            <Link to="/research" className="hover:text-teal-300">Research</Link>
            <Link to="/login" className="hover:text-teal-300">Sign In</Link>
            <Link to="/dashboard" className="hover:text-teal-300">Dashboard</Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
