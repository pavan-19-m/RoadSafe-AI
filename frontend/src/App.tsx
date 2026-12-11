import React, { Suspense, lazy } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AuthProvider, ProtectedRoute } from "./lib/auth";
import { Layout } from "./components/Layout";
import { LoadingSkeleton } from "./components/UiPrimitives";
import { LandingPage } from "./pages/LandingPage";
import { LoginPage } from "./pages/LoginPage";

const ResearchPage = lazy(() => import("./pages/ResearchPage").then((m) => ({ default: m.ResearchPage })));
const DashboardPage = lazy(() => import("./pages/DashboardPage").then((m) => ({ default: m.DashboardPage })));
const DatasetsPage = lazy(() => import("./pages/DatasetsPage").then((m) => ({ default: m.DatasetsPage })));
const AnalysisPage = lazy(() => import("./pages/AnalysisPage").then((m) => ({ default: m.AnalysisPage })));
const HotspotsPage = lazy(() => import("./pages/HotspotsPage").then((m) => ({ default: m.HotspotsPage })));
const ModelsPage = lazy(() => import("./pages/ModelsPage").then((m) => ({ default: m.ModelsPage })));
const TrainingPage = lazy(() => import("./pages/TrainingPage").then((m) => ({ default: m.TrainingPage })));
const PredictionPage = lazy(() => import("./pages/PredictionPage").then((m) => ({ default: m.PredictionPage })));
const SimulatorPage = lazy(() => import("./pages/SimulatorPage").then((m) => ({ default: m.SimulatorPage })));
const BatchPredictionPage = lazy(() => import("./pages/BatchPredictionPage").then((m) => ({ default: m.BatchPredictionPage })));
const ExplainabilityPage = lazy(() => import("./pages/ExplainabilityPage").then((m) => ({ default: m.ExplainabilityPage })));
const ImagesPage = lazy(() => import("./pages/ImagesPage").then((m) => ({ default: m.ImagesPage })));
const GalleryPage = lazy(() => import("./pages/GalleryPage").then((m) => ({ default: m.GalleryPage })));
const ExperimentsPage = lazy(() => import("./pages/ExperimentsPage").then((m) => ({ default: m.ExperimentsPage })));
const ReportsPage = lazy(() => import("./pages/ReportsPage").then((m) => ({ default: m.ReportsPage })));
const SettingsPage = lazy(() => import("./pages/SettingsPage").then((m) => ({ default: m.SettingsPage })));
const AdminPage = lazy(() => import("./pages/AdminPage").then((m) => ({ default: m.AdminPage })));

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
});

class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: "" };
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error.message };
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="flex min-h-screen items-center justify-center bg-[#101820] p-6 text-[#F2F4F5]">
          <div className="max-w-md rounded-xl border border-[#E04F45]/40 bg-[#172633] p-6">
            <h1 className="text-base font-semibold text-[#E04F45]">Application Error</h1>
            <p className="mt-2 text-xs text-[#A7B1BA]">{this.state.message}</p>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

function ProtectedLayout({
  children,
  roles,
}: {
  children: React.ReactNode;
  roles?: Array<"ADMIN" | "ANALYST" | "VIEWER">;
}) {
  return (
    <ProtectedRoute roles={roles}>
      <Layout>
        <Suspense fallback={<LoadingSkeleton rows={6} />}>{children}</Suspense>
      </Layout>
    </ProtectedRoute>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <QueryClientProvider client={queryClient}>
        <AuthProvider>
          <BrowserRouter>
            <Suspense fallback={<div className="min-h-screen bg-[#101820] p-8"><LoadingSkeleton rows={5} /></div>}>
              <Routes>
                <Route path="/" element={<LandingPage />} />
                <Route path="/research" element={<ResearchPage />} />
                <Route path="/login" element={<LoginPage />} />
                <Route path="/register" element={<LoginPage />} />
                <Route path="/forgot-password" element={<LoginPage />} />
                <Route path="/reset-password" element={<LoginPage />} />

                <Route path="/dashboard" element={<ProtectedLayout><DashboardPage /></ProtectedLayout>} />
                <Route path="/datasets" element={<ProtectedLayout><DatasetsPage /></ProtectedLayout>} />
                <Route path="/datasets/:id" element={<ProtectedLayout><DatasetsPage /></ProtectedLayout>} />
                <Route path="/data-quality" element={<ProtectedLayout><DatasetsPage /></ProtectedLayout>} />
                <Route path="/analysis" element={<ProtectedLayout><AnalysisPage /></ProtectedLayout>} />
                <Route path="/hotspots" element={<ProtectedLayout><HotspotsPage /></ProtectedLayout>} />
                <Route path="/models" element={<ProtectedLayout><ModelsPage /></ProtectedLayout>} />
                <Route path="/models/training" element={<ProtectedLayout roles={["ADMIN", "ANALYST"]}><TrainingPage /></ProtectedLayout>} />
                <Route path="/models/registry" element={<ProtectedLayout><ModelsPage mode="registry" /></ProtectedLayout>} />
                <Route path="/models/evaluation" element={<ProtectedLayout><ModelsPage /></ProtectedLayout>} />
                <Route path="/prediction" element={<ProtectedLayout roles={["ADMIN", "ANALYST"]}><PredictionPage /></ProtectedLayout>} />
                <Route path="/simulator" element={<ProtectedLayout roles={["ADMIN", "ANALYST"]}><SimulatorPage /></ProtectedLayout>} />
                <Route path="/batch-prediction" element={<ProtectedLayout roles={["ADMIN", "ANALYST"]}><BatchPredictionPage /></ProtectedLayout>} />
                <Route path="/explainability/shap" element={<ProtectedLayout><ExplainabilityPage /></ProtectedLayout>} />
                <Route path="/images" element={<ProtectedLayout><ImagesPage /></ProtectedLayout>} />
                <Route path="/images/gradcam" element={<ProtectedLayout><GalleryPage /></ProtectedLayout>} />
                <Route path="/gallery" element={<ProtectedLayout><GalleryPage /></ProtectedLayout>} />
                <Route path="/experiments" element={<ProtectedLayout><ExperimentsPage /></ProtectedLayout>} />
                <Route path="/reports" element={<ProtectedLayout><ReportsPage /></ProtectedLayout>} />
                <Route path="/profile" element={<ProtectedLayout><SettingsPage /></ProtectedLayout>} />
                <Route path="/settings" element={<ProtectedLayout><SettingsPage /></ProtectedLayout>} />
                <Route path="/admin/users" element={<ProtectedLayout roles={["ADMIN"]}><AdminPage /></ProtectedLayout>} />
                <Route path="/admin/audit" element={<ProtectedLayout roles={["ADMIN"]}><AdminPage /></ProtectedLayout>} />
                <Route path="/admin/system" element={<ProtectedLayout roles={["ADMIN"]}><AdminPage /></ProtectedLayout>} />

                <Route path="*" element={<Navigate to="/dashboard" replace />} />
              </Routes>
            </Suspense>
          </BrowserRouter>
        </AuthProvider>
      </QueryClientProvider>
    </ErrorBoundary>
  );
}
