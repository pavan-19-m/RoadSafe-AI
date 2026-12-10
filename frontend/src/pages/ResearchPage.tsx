import { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, BookOpen, Brain, ExternalLink, FileText } from "lucide-react";
import { MarkdownViewer } from "../components/MarkdownViewer";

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
    authors: "A. Eslamian, A. A. Aghaei, Q. Cheng",
    year: 2025,
    venue: "arXiv:2504.06559 / Springer",
    doi: "10.48550/arXiv.2504.06559",
    relevance: "Demonstrates KAN competitiveness against GBDTs on structured tabular classification.",
  },
  {
    title: "Kolmogorov-Arnold Network Autoencoders",
    authors: "M. Moradi, S. Panahi, E. Bollt, Y.-C. Lai",
    year: 2024,
    venue: "arXiv:2410.02077",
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

interface DocListItem {
  id: string;
  title: string;
}

export function ResearchPage() {
  const [selectedDocId, setSelectedDocId] = useState<string>("literature_review");

  const { data: docsList } = useQuery({
    queryKey: ["public-research-docs"],
    queryFn: async () => {
      const res = await fetch("/api/v1/public/research-docs");
      if (!res.ok) return { documents: [] as DocListItem[] };
      return res.json() as Promise<{ documents: DocListItem[] }>;
    },
  });

  const { data: docContent, isLoading: docLoading } = useQuery({
    queryKey: ["public-research-doc", selectedDocId],
    queryFn: async () => {
      const res = await fetch(`/api/v1/public/research-docs/${selectedDocId}`);
      if (!res.ok) return null;
      return res.json() as Promise<{ id: string; title: string; content: string }>;
    },
    enabled: !!selectedDocId,
  });

  return (
    <div className="min-h-screen bg-[#101820] text-[#F2F4F5]">
      <header className="border-b border-[#253A4D] bg-[#172633]/90">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 lg:px-6">
          <Link to="/" className="inline-flex items-center gap-2 text-sm font-medium text-[#A7B1BA] hover:text-white">
            <ArrowLeft className="h-4 w-4" /> Back to Home
          </Link>
          <div className="flex items-center gap-3">
            <Link to="/login" className="text-xs text-[#A7B1BA] hover:text-[#E04F45]">Sign In</Link>
            <Link to="/dashboard" className="rs-btn-primary px-3 py-1.5 text-xs">
              Dashboard
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-10 px-4 py-10 lg:px-6">
        <div>
          <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#E04F45]">
            <BookOpen className="h-4 w-4" /> Academic Research &amp; Literature Review
          </div>
          <h1 className="mt-2 text-3xl font-bold text-[#F2F4F5]">
            Hybrid Attention-KAN-Autoencoder (HAKA) Research Portal
          </h1>
          <p className="mt-2 max-w-3xl text-sm text-[#A7B1BA]">
            Evidence-based literature comparison, research gap analysis, architectural justification, and verified documentation.
          </p>
        </div>

        <section className="grid gap-6 lg:grid-cols-2">
          <div className="rs-card p-6">
            <h2 className="flex items-center gap-2 text-base font-semibold text-[#F2F4F5]">
              <Brain className="h-4 w-4 text-[#E04F45]" /> Research Gap &amp; HAKA Positioning
            </h2>
            <p className="mt-3 text-xs leading-relaxed text-[#A7B1BA]">
              Prior road-accident studies predominantly benchmark tree ensembles or standard MLPs, while recent KAN
              studies explore standalone spline networks or transformers. HAKA is a{" "}
              <strong className="text-[#F2F4F5]">proposed architectural combination</strong> uniting an unsupervised
              Autoencoder bottleneck, feature-wise Latent Attention, and KANLinear classification layers with joint
              multi-task loss.
            </p>
          </div>
          <div className="rs-card p-6">
            <h2 className="text-base font-semibold text-[#F2F4F5]">Empirical Benchmark Summary</h2>
            <ul className="mt-3 space-y-1.5 font-mono text-xs text-[#A7B1BA]">
              <li>Proposed HAKA v2 (N_test = 1,848): Macro-F1 0.3924 | Accuracy 84.36%</li>
              <li>Gradient Boosting v2 (N_test = 1,848): Macro-F1 0.3782 | Accuracy 61.80%</li>
              <li>Standalone KAN v2 (N_test = 1,848): Macro-F1 0.3689 | Accuracy 83.87%</li>
              <li>Logistic Regression v2 (N_test = 1,848): Macro-F1 0.3148 | Accuracy 48.48%</li>
              <li>Accident Scene CNN (ResNet18, N_test = 25): Accuracy 92.00% | Macro-F1 0.9199</li>
              <li>Road Hazard CNN v2 (N_test = 23): Accuracy 86.96% | Macro-F1 0.8655</li>
            </ul>
          </div>
        </section>

        {/* Interactive Research Documents Viewer */}
        <section className="rs-card p-5">
          <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-[#F2F4F5]">
            <FileText className="h-4 w-4 text-[#E04F45]" /> Research Documents &amp; Methodology Viewer
          </div>
          <div className="grid gap-4 lg:grid-cols-12">
            <div className="space-y-1.5 lg:col-span-3">
              {(docsList?.documents || []).map((d) => (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => setSelectedDocId(d.id)}
                  className={`w-full rounded-md px-3 py-2 text-left text-xs font-medium transition-colors ${
                    selectedDocId === d.id
                      ? "border border-[#E04F45]/60 bg-[#E04F45]/15 text-white"
                      : "border border-[#253A4D] bg-[#101820] text-[#A7B1BA] hover:text-white"
                  }`}
                >
                  {d.title}
                </button>
              ))}
            </div>
            <div className="rounded-md border border-[#253A4D] bg-[#101820] p-5 lg:col-span-9">
              {docLoading ? (
                <div className="text-xs text-[#A7B1BA]">Loading document...</div>
              ) : docContent ? (
                <MarkdownViewer content={docContent.content} isRaw={selectedDocId === "bibliography"} />
              ) : (
                <div className="text-xs text-[#A7B1BA]">Select a research document on the left to read its contents.</div>
              )}
            </div>
          </div>
        </section>

        <section className="rs-card overflow-hidden">
          <div className="border-b border-[#253A4D] px-5 py-4">
            <h2 className="text-sm font-semibold text-[#F2F4F5]">Verified Peer-Reviewed &amp; ArXiv Literature ({VERIFIED_PAPERS.length} Papers)</h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#253A4D] text-[#A7B1BA]">
                <tr>
                  <th className="px-4 py-3">Title &amp; Authors</th>
                  <th className="px-4 py-3">Year / Venue</th>
                  <th className="px-4 py-3">DOI</th>
                  <th className="px-4 py-3">Relevance to RoadSafe AI</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#253A4D]/60">
                {VERIFIED_PAPERS.map((p) => (
                  <tr key={p.doi}>
                    <td className="px-4 py-3">
                      <div className="font-medium text-[#F2F4F5]">{p.title}</div>
                      <div className="mt-0.5 text-[11px] text-[#A7B1BA]">{p.authors}</div>
                    </td>
                    <td className="px-4 py-3 text-[#A7B1BA]">{p.year} &middot; {p.venue}</td>
                    <td className="px-4 py-3">
                      <a
                        href={`https://doi.org/${p.doi}`}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-[#E04F45] hover:underline"
                      >
                        {p.doi} <ExternalLink className="h-3 w-3" />
                      </a>
                    </td>
                    <td className="px-4 py-3 text-[#A7B1BA]">{p.relevance}</td>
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
