import { Link } from "react-router-dom";
import { ArrowLeft, BookOpen, Brain, ExternalLink } from "lucide-react";

const VERIFIED_PAPERS = [
  {
    title: "KAN: Kolmogorov-Arnold Networks",
    authors: "Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljacic, T. Y. Hou, M. Tegmark",
    year: 2024,
    venue: "arXiv:2404.19756",
    doi: "10.48550/arXiv.2404.19756",
    relevance: "Foundational B-spline edge-activation architecture used in Standalone KAN and HAKA.",
  },
  {
    title: "TabKAN: Advancing Tabular Data Analysis using Kolmogorov-Arnold Network",
    authors: "TabKAN Authors",
    year: 2025,
    venue: "arXiv:2504.06559 / Springer",
    doi: "10.48550/arXiv.2504.06559",
    relevance: "Demonstrates KAN competitiveness against GBDTs on structured tabular classification.",
  },
  {
    title: "Kolmogorov-Arnold Network Autoencoders",
    authors: "arXiv:2410.02077",
    year: 2024,
    venue: "arXiv Preprint",
    doi: "10.48550/arXiv.2410.02077",
    relevance: "Investigates representation learning and reconstruction with KAN-based autoencoders.",
  },
  {
    title: "TabNet: Attentive Interpretable Tabular Learning",
    authors: "S. O. Arik, T. Pfister",
    year: 2021,
    venue: "AAAI Conference on Artificial Intelligence",
    doi: "10.1609/aaai.v35i8.16826",
    relevance: "Motivates feature-wise attention mechanisms for tabular decision-making.",
  },
  {
    title: "Prediction of Road Traffic Accident Severity Using Machine Learning Techniques in the Case of Addis Ababa",
    authors: "B. Z. Wubineh, Y. A. Asamenew, S. M. Kassa",
    year: 2024,
    venue: "EAI/Springer Innovations in Communication and Computing",
    doi: "10.1007/978-3-031-64495-5_10",
    relevance: "Directly studies Addis Ababa RTA severity classification under class imbalance.",
  },
  {
    title: "Identification of determinant factors for crash severity levels occurred in Addis Ababa City, Ethiopia, from 2017 to 2020",
    authors: "T. Bekelcho, A. B. Olani, A. Woldemeskel, M. Alemayehu, G. Guta",
    year: 2023,
    venue: "BMC Public Health",
    doi: "10.1186/s12889-023-16785-3",
    relevance: "Statistical validation of Slight, Serious, and Fatal severity factors on 2017-2020 Addis Ababa data.",
  },
  {
    title: "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization",
    authors: "R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra",
    year: 2017,
    venue: "IEEE ICCV",
    doi: "10.1109/ICCV.2017.74",
    relevance: "Exact gradient-weighted localization algorithm implemented in RoadSafe CNN visual analysis.",
  },
  {
    title: "A Unified Approach to Interpreting Model Predictions (SHAP)",
    authors: "S. M. Lundberg, S.-I. Lee",
    year: 2017,
    venue: "NeurIPS",
    doi: "10.48550/arXiv.1705.07874",
    relevance: "Game-theoretic Shapley attribution implemented for tabular model explainability.",
  },
  {
    title: "A Review of Vision-Based Pothole Detection Methods Using Computer Vision and Machine Learning",
    authors: "Y. Safyari, M. Mahdianpari, H. Shiri",
    year: 2024,
    venue: "Sensors",
    doi: "10.3390/s24175652",
    relevance: "Surveys CNN road-surface pothole classification methodologies and limitations.",
  },
];

export function ResearchPage() {
  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/60">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 lg:px-6">
          <Link to="/" className="inline-flex items-center gap-2 text-sm font-medium text-slate-300 hover:text-white">
            <ArrowLeft className="h-4 w-4" /> Back to Home
          </Link>
          <div className="flex items-center gap-3">
            <Link to="/login" className="text-xs text-slate-300 hover:text-teal-300">Sign In</Link>
            <Link to="/dashboard" className="rounded-lg bg-teal-600 px-3 py-1.5 text-xs font-semibold text-white">Dashboard</Link>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-10 px-4 py-10 lg:px-6">
        <div>
          <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-teal-400">
            <BookOpen className="h-4 w-4" /> Academic Research &amp; Literature Review
          </div>
          <h1 className="mt-2 text-3xl font-bold text-slate-100">
            Hybrid Attention-KAN-Autoencoder (HAKA) Research Portal
          </h1>
          <p className="mt-2 max-w-3xl text-sm text-slate-400">
            Evidence-based literature comparison, research gap analysis, and architectural justification for RoadSafe AI.
          </p>
        </div>

        <section className="grid gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-6">
            <h2 className="flex items-center gap-2 text-base font-semibold text-slate-100">
              <Brain className="h-4 w-4 text-teal-400" /> Research Gap &amp; HAKA Positioning
            </h2>
            <p className="mt-3 text-xs leading-relaxed text-slate-300">
              Prior road-accident studies predominantly benchmark tree ensembles or standard MLPs, while recent KAN
              studies explore standalone spline networks or transformers. HAKA is a <strong>proposed architectural combination</strong>
              uniting an unsupervised Autoencoder bottleneck, feature-wise Latent Attention, and KANLinear classification
              layers with joint multi-task loss. We report empirically where HAKA outperforms linear baselines and where
              HistGradientBoosting retains higher Macro-F1 under extreme class imbalance.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-6">
            <h2 className="text-base font-semibold text-slate-100">Empirical Benchmark Summary (N_test = 1,848)</h2>
            <ul className="mt-3 space-y-1.5 text-xs text-slate-300">
              <li>HistGradientBoosting: Macro-F1 0.3849 | Accuracy 63.10%</li>
              <li>Standalone KAN: Macro-F1 0.3616 | Accuracy 83.06%</li>
              <li>Proposed HAKA: Macro-F1 0.3556 | Accuracy 82.47%</li>
              <li>Logistic Regression: Macro-F1 0.3172 | Accuracy 48.86%</li>
              <li>Road Hazard CNN (N_test = 17): Accuracy 88.24% | Macro-F1 0.8786</li>
            </ul>
          </div>
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900/70 overflow-hidden">
          <div className="border-b border-slate-800 px-5 py-4">
            <h2 className="text-sm font-semibold text-slate-100">Verified Peer-Reviewed &amp; ArXiv Literature ({VERIFIED_PAPERS.length} Papers)</h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="px-4 py-3">Title &amp; Authors</th>
                  <th className="px-4 py-3">Year / Venue</th>
                  <th className="px-4 py-3">DOI</th>
                  <th className="px-4 py-3">Relevance to RoadSafe AI</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {VERIFIED_PAPERS.map((p) => (
                  <tr key={p.doi}>
                    <td className="px-4 py-3">
                      <div className="font-medium text-slate-100">{p.title}</div>
                      <div className="mt-0.5 text-[11px] text-slate-400">{p.authors}</div>
                    </td>
                    <td className="px-4 py-3 text-slate-300">{p.year} &middot; {p.venue}</td>
                    <td className="px-4 py-3">
                      <a
                        href={`https://doi.org/${p.doi}`}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-teal-400 hover:underline"
                      >
                        {p.doi} <ExternalLink className="h-3 w-3" />
                      </a>
                    </td>
                    <td className="px-4 py-3 text-slate-300">{p.relevance}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </main>
    </div>
  );
}
