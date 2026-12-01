import React, { useState } from "react";
import { NavLink, useLocation } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Brain,
  Camera,
  Database,
  FileText,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  Settings,
  Shield,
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
  { to: "/dashboard", label: "Dashboard", icon: <LayoutDashboard className="h-4 w-4" /> },
  { to: "/datasets", label: "Datasets & Quality", icon: <Database className="h-4 w-4" /> },
  { to: "/analysis", label: "Exploratory Analysis", icon: <BarChart3 className="h-4 w-4" /> },
  { to: "/models", label: "Models & Training", icon: <Layers className="h-4 w-4" /> },
  { to: "/prediction", label: "Severity Prediction", icon: <Activity className="h-4 w-4" />, roles: ["ADMIN", "ANALYST"] },
  { to: "/explainability/shap", label: "SHAP Explainability", icon: <Sparkles className="h-4 w-4" /> },
  { to: "/images", label: "Road CNN & Grad-CAM", icon: <Camera className="h-4 w-4" /> },
  { to: "/reports", label: "Reports", icon: <FileText className="h-4 w-4" /> },
  { to: "/settings", label: "Profile & Settings", icon: <Settings className="h-4 w-4" /> },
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
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      {/* Mobile backdrop */}
      {open && (
        <div
          className="fixed inset-0 z-30 bg-black/60 lg:hidden"
          onClick={() => setOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-slate-800 bg-slate-900/95 transition-transform lg:static lg:translate-x-0 ${
          open ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-14 items-center justify-between border-b border-slate-800 px-4">
          <div className="flex items-center gap-2.5">
            <Brain className="h-5 w-5 text-teal-400" />
            <div>
              <div className="text-sm font-semibold tracking-tight text-slate-100">RoadSafe AI</div>
              <div className="text-[11px] text-slate-400">HAKA Research Platform</div>
            </div>
          </div>
          <button
            type="button"
            className="rounded p-1 text-slate-400 hover:text-slate-100 lg:hidden"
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
              onClick={() => setOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-teal-500/15 text-teal-300 border border-teal-500/30"
                    : "text-slate-400 hover:bg-slate-800/70 hover:text-slate-100"
                }`
              }
            >
              {item.icon}
              <span>{item.label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="border-t border-slate-800 p-3">
          <div className="mb-2 rounded-lg bg-slate-800/50 px-3 py-2">
            <div className="truncate text-xs font-medium text-slate-200">{user?.full_name}</div>
            <div className="truncate text-[11px] text-slate-400">{user?.email}</div>
            <div className="mt-1 inline-block rounded bg-slate-700 px-1.5 py-0.5 text-[10px] font-semibold text-teal-300">
              {user?.role}
            </div>
          </div>
          <button
            type="button"
            onClick={() => logout()}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800 hover:text-white"
          >
            <LogOut className="h-3.5 w-3.5" />
            Sign Out
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex flex-1 flex-col min-w-0">
        <header className="flex h-14 items-center justify-between border-b border-slate-800 bg-slate-900/50 px-4 lg:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              className="rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:text-white lg:hidden"
              onClick={() => setOpen(true)}
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="text-xs text-slate-400">
              RoadSafe AI {breadcrumbs.map((b, i) => <span key={i}> / <span className="text-slate-200">{b}</span></span>)}
            </div>
          </div>
          <div className="text-xs text-slate-500">Research &amp; Decision-Support Prototype</div>
        </header>

        <main className="flex-1 p-4 lg:p-6 max-w-7xl w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}
