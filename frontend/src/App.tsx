import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AuthProvider, ProtectedRoute } from "./lib/auth";
import { Layout } from "./components/Layout";
import { LandingPage } from "./pages/LandingPage";
import { ResearchPage } from "./pages/ResearchPage";
import { LoginPage } from "./pages/LoginPage";
import { DashboardPage } from "./pages/DashboardPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { AnalysisPage } from "./pages/AnalysisPage";
import { TrainingPage } from "./pages/TrainingPage";
import { ModelsPage } from "./pages/ModelsPage";
import { PredictionPage } from "./pages/PredictionPage";
import { ExplainabilityPage } from "./pages/ExplainabilityPage";
import { ImagesPage } from "./pages/ImagesPage";
import { GalleryPage } from "./pages/GalleryPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { ReportsPage } from "./pages/ReportsPage";
import { SettingsPage } from "./pages/SettingsPage";
import { AdminPage } from "./pages/AdminPage";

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
        <div className="flex min-h-screen items-center justify-center bg-slate-950 p-6 text-slate-200">
          <div className="max-w-md rounded-xl border border-rose-500/30 bg-rose-500/10 p-6">
            <h1 className="text-base font-semibold text-rose-300">Application Error</h1>
            <p className="mt-2 text-xs text-rose-200">{this.state.message}</p>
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
      <Layout>{children}</Layout>
    </ProtectedRoute>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <QueryClientProvider client={queryClient}>
        <AuthProvider>
          <BrowserRouter>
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
              <Route path="/models" element={<ProtectedLayout><ModelsPage /></ProtectedLayout>} />
              <Route path="/models/training" element={<ProtectedLayout roles={["ADMIN"]}><TrainingPage /></ProtectedLayout>} />
              <Route path="/models/registry" element={<ProtectedLayout><ModelsPage mode="registry" /></ProtectedLayout>} />
              <Route path="/models/evaluation" element={<ProtectedLayout><ModelsPage /></ProtectedLayout>} />
              <Route path="/prediction" element={<ProtectedLayout roles={["ADMIN", "ANALYST"]}><PredictionPage /></ProtectedLayout>} />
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
          </BrowserRouter>
        </AuthProvider>
      </QueryClientProvider>
    </ErrorBoundary>
  );
}
