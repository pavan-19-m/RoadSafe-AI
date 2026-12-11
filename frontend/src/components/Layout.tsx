import React, { useState } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import {
  Activity,
  BarChart3,
  BookOpen,
  Camera,
  Database,
  FileSpreadsheet,
  FileText,
  History,
  Images,
  Layers,
  LayoutDashboard,
  LogOut,
  MapPin,
  Menu,
  Settings,
  Shield,
  Sliders,
  Sparkles,
  X,
} from "lucide-react";
import { useAuth } from "../lib/auth";

interface NavItem {
  to: string;
  label: string;
  icon: React.ReactNode;
  roles?: Array<"ADMIN" | "ANALYST" | "VIEWER">;
}

const NAV_ITEMS: NavItem[] = [
  { to: "/dashboard", label: "Overview", icon: <LayoutDashboard className="h-4 w-4" /> },
  { to: "/prediction", label: "Severity Prediction", icon: <Activity className="h-4 w-4" />, roles: ["ADMIN", "ANALYST"] },
  { to: "/simulator", label: "What-If Simulator", icon: <Sliders className="h-4 w-4" />, roles: ["ADMIN", "ANALYST"] },
  { to: "/batch-prediction", label: "Batch Prediction", icon: <FileSpreadsheet className="h-4 w-4" />, roles: ["ADMIN", "ANALYST"] },
  { to: "/images", label: "Accident Intelligence", icon: <Camera className="h-4 w-4" /> },
  { to: "/gallery", label: "Grad-CAM Studio", icon: <Images className="h-4 w-4" /> },
  { to: "/explainability/shap", label: "SHAP Explainability", icon: <Sparkles className="h-4 w-4" /> },
  { to: "/models/training", label: "Model Training", icon: <Layers className="h-4 w-4" />, roles: ["ADMIN", "ANALYST"] },
{ to: "/models/registry", label: "Model Registry", icon: <Layers className="h-4 w-4" /> },
{ to: "/models", label: "Models & Ablation", icon: <Layers className="h-4 w-4" /> },
  { to: "/datasets", label: "Dataset Intelligence", icon: <Database className="h-4 w-4" /> },
  { to: "/analysis", label: "EDA & Quality", icon: <BarChart3 className="h-4 w-4" /> },
  { to: "/hotspots", label: "Hotspot Analytics", icon: <MapPin className="h-4 w-4" /> },
  { to: "/experiments", label: "Experiment History", icon: <History className="h-4 w-4" /> },
  { to: "/reports", label: "Reports (MD / PDF)", icon: <FileText className="h-4 w-4" /> },
  { to: "/research", label: "Research Hub", icon: <BookOpen className="h-4 w-4" /> },
  { to: "/settings", label: "Settings", icon: <Settings className="h-4 w-4" /> },
  { to: "/admin/users", label: "Administration", icon: <Shield className="h-4 w-4" />, roles: ["ADMIN"] },
];

export function Layout({ children }: { children: React.ReactNode }) {
  const { user, logout } = useAuth();
  const [open, setOpen] = useState(false);
  const location = useLocation();

  const visibleItems = NAV_ITEMS.filter(
    (item) => !item.roles || (user && item.roles.includes(user.role))
  );

  const breadcrumbs = location.pathname
    .split("/")
    .filter(Boolean)
    .map((seg) => seg.charAt(0).toUpperCase() + seg.slice(1));

  return (
    <div className="flex min-h-screen bg-[#101820] text-[#F2F4F5]">
      {open && (
        <div
          className="fixed inset-0 z-30 bg-black/60 lg:hidden"
          onClick={() => setOpen(false)}
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-[#253A4D] bg-[#172633] transition-transform lg:static lg:translate-x-0 ${
          open ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-14 items-center justify-between border-b border-[#253A4D] px-4">
          <Link to="/" className="flex items-center gap-2.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-[#E04F45]" />
            <div>
              <div className="text-sm font-bold tracking-wider uppercase text-[#F2F4F5]">
                RoadSafe <span className="text-[#E04F45]">AI</span>
              </div>
              <div className="text-[10px] text-[#A7B1BA]">HAKA Research Platform</div>
            </div>
          </Link>
          <button
            type="button"
            className="rounded p-1 text-[#A7B1BA] hover:text-white lg:hidden"
            onClick={() => setOpen(false)}
            aria-label="Close navigation"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 overflow-y-auto p-3" aria-label="Main navigation">
          {visibleItems.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/models"}
              onClick={() => setOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition-colors ${
                  isActive
                    ? "border border-[#E04F45]/40 bg-[#E04F45]/15 text-white"
                    : "text-[#A7B1BA] hover:bg-[#1D3040] hover:text-[#F2F4F5]"
                }`
              }
            >
              {item.icon}
              <span>{item.label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="border-t border-[#253A4D] p-3">
          <div className="mb-2 rounded-lg bg-[#101820] px-3 py-2">
            <div className="truncate text-xs font-medium text-[#F2F4F5]">{user?.full_name}</div>
            <div className="truncate text-[11px] text-[#A7B1BA]">{user?.email}</div>
            <div className="mt-1 inline-block rounded bg-[#1D3040] px-1.5 py-0.5 text-[10px] font-semibold text-[#E04F45]">
              {user?.role}
            </div>
          </div>
          <button
            type="button"
            onClick={() => logout()}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-[#253A4D] px-3 py-1.5 text-xs font-medium text-[#A7B1BA] hover:bg-[#1D3040] hover:text-white"
          >
            <LogOut className="h-3.5 w-3.5" />
            Sign Out
          </button>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 items-center justify-between border-b border-[#253A4D] bg-[#172633]/80 px-4 lg:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              className="rounded-lg border border-[#253A4D] p-1.5 text-[#A7B1BA] hover:text-white lg:hidden"
              onClick={() => setOpen(true)}
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="text-xs text-[#A7B1BA]">
              RoadSafe AI{" "}
              {breadcrumbs.map((b, i) => (
                <span key={i}>
                  {" "}
                  / <span className="text-[#F2F4F5]">{b}</span>
                </span>
              ))}
            </div>
          </div>
          <Link to="/" className="text-xs text-[#A7B1BA] hover:text-[#F2F4F5]">
            Public Home
          </Link>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 lg:p-6">{children}</main>
      </div>
    </div>
  );
}
