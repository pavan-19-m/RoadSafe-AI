import { Link } from "react-router-dom";
import { ArrowRight, ExternalLink } from "lucide-react";

const RESEARCH_HIGHLIGHTS = [
  {
    title: "KAN: Kolmogorov-Arnold Networks",
    meta: "Liu et al. (2024) // arXiv:2404.19756",
    doi: "10.48550/arXiv.2404.19756",
    topic: "Learnable B-spline edge activations",
  },
  {
    title: "Grad-CAM: Visual Explanations from Deep Networks",
    meta: "Selvaraju et al. (2017) // IEEE ICCV",
    doi: "10.1109/ICCV.2017.74",
    topic: "Gradient-based convolutional localization",
  },
  {
    title: "A Unified Approach to Interpreting Model Predictions (SHAP)",
    meta: "Lundberg & Lee (2017) // NeurIPS",
    doi: "10.48550/arXiv.1705.07874",
    topic: "Game-theoretic tabular attribution",
  },
  {
    title: "Prediction of Road Traffic Accident Severity in Addis Ababa",
    meta: "Wubineh et al. (2024) // EAI Springer",
    doi: "10.1007/978-3-031-64495-5_10",
    topic: "Imbalanced RTA severity modeling",
  },
];

export function ResearchSection() {
  return (
    <section id="research" className="border-t border-[#253A4D]/60 bg-[#101820] py-24">
      <div className="mx-auto max-w-7xl px-4 lg:px-8">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div>
            <div className="text-xs font-semibold tracking-[0.2em] uppercase text-[#E04F45]">
              06 / Academic Foundation
            </div>
            <h2 className="mt-3 text-3xl font-bold tracking-tight text-[#F2F4F5] sm:text-4xl">
              Built on research. Designed for exploration.
            </h2>
            <p className="mt-2 max-w-2xl text-sm text-[#A7B1BA]">
              Grounded in peer-reviewed studies across Kolmogorov-Arnold Networks, representation autoencoders,
              attention mechanisms, SHAP interpretability, and Grad-CAM visual localization.
            </p>
          </div>
          <Link
            to="/research"
            className="inline-flex w-fit items-center gap-2 rounded-md border border-[#253A4D] bg-[#172633] px-4 py-2 text-xs font-semibold text-[#F2F4F5] transition-colors hover:border-[#E04F45]"
          >
            Explore Research <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        <div className="mt-10 grid gap-4 md:grid-cols-2">
          {RESEARCH_HIGHLIGHTS.map((p) => (
            <div key={p.doi} className="rs-card p-5">
              <div className="font-mono text-[10px] tracking-wider uppercase text-[#A7B1BA]">{p.topic}</div>
              <h3 className="mt-2 text-base font-semibold text-[#F2F4F5]">{p.title}</h3>
              <div className="mt-1 text-xs text-[#A7B1BA]">{p.meta}</div>
              <a
                href={`https://doi.org/${p.doi}`}
                target="_blank"
                rel="noreferrer"
                className="mt-3 inline-flex items-center gap-1 font-mono text-[11px] text-[#E04F45] hover:underline"
              >
                DOI: {p.doi} <ExternalLink className="h-3 w-3" />
              </a>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
