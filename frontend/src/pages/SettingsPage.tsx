import { useAuth } from "../lib/auth";
import { PageHeader, StatusBadge } from "../components/UiPrimitives";

export function SettingsPage() {
  const { user } = useAuth();
  return (
    <div className="space-y-6">
      <PageHeader title="Profile &amp; Settings" subtitle="Account identity, role permissions, and session details." />
      <div className="max-w-xl rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3 text-sm">
        <div className="flex justify-between border-b border-slate-800 pb-2">
          <span className="text-slate-400">Full Name</span>
          <span className="font-medium text-slate-100">{user?.full_name}</span>
        </div>
        <div className="flex justify-between border-b border-slate-800 pb-2">
          <span className="text-slate-400">Email</span>
          <span className="font-medium text-slate-100">{user?.email}</span>
        </div>
        <div className="flex justify-between border-b border-slate-800 pb-2">
          <span className="text-slate-400">Assigned Role</span>
          <StatusBadge status={user?.role || "VIEWER"} />
        </div>
        <div className="flex justify-between">
          <span className="text-slate-400">Account Status</span>
          <StatusBadge status={user?.is_active ? "ACTIVE" : "INACTIVE"} />
        </div>
      </div>
    </div>
  );
}
