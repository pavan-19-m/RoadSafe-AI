import React, { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { apiRequest, ApiError } from "../lib/api";
import { ErrorAlert, LoadingSkeleton, PageHeader, StatusBadge } from "../components/UiPrimitives";

interface AdminUser {
  id: string;
  email: string;
  full_name: string;
  role: string;
  is_active: boolean;
}

interface AuditItem {
  id: string;
  action: string;
  resource_type: string;
  user_id?: string;
  created_at: string;
}

export function AdminPage() {
  const qc = useQueryClient();
  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState("ANALYST");
  const [err, setErr] = useState<string | null>(null);

  const { data: users, isLoading } = useQuery({
    queryKey: ["admin-users"],
    queryFn: () => apiRequest<AdminUser[]>("/users"),
  });

  const { data: auditLogs } = useQuery({
    queryKey: ["admin-audit"],
    queryFn: () => apiRequest<AuditItem[]>("/admin/audit-logs?limit=25"),
  });

  const { data: sysInfo } = useQuery({
    queryKey: ["admin-system"],
    queryFn: () => apiRequest<Record<string, unknown>>("/admin/system"),
  });

  const handleCreateUser = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    try {
      await apiRequest("/users", {
        method: "POST",
        body: JSON.stringify({ email, full_name: fullName, password, role }),
      });
      setEmail("");
      setFullName("");
      setPassword("");
      await qc.invalidateQueries({ queryKey: ["admin-users"] });
    } catch (error) {
      setErr(error instanceof ApiError ? error.message : "Failed to create user");
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader title="System Administration" subtitle="Manage RBAC user accounts, audit logs, and runtime configuration." />

      {err && <ErrorAlert message={err} />}

      <form onSubmit={handleCreateUser} className="grid gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 sm:grid-cols-5">
        <input type="email" required placeholder="Email" value={email} onChange={(e) => setEmail(e.target.value)} className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs" />
        <input type="text" required placeholder="Full Name" value={fullName} onChange={(e) => setFullName(e.target.value)} className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs" />
        <input type="password" required minLength={8} placeholder="Password" value={password} onChange={(e) => setPassword(e.target.value)} className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs" />
        <select value={role} onChange={(e) => setRole(e.target.value)} className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs">
          <option value="ADMIN">ADMIN</option>
          <option value="ANALYST">ANALYST</option>
          <option value="VIEWER">VIEWER</option>
        </select>
        <button type="submit" className="rounded-lg bg-teal-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-teal-500">
          Create User
        </button>
      </form>

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h2 className="mb-3 text-sm font-semibold text-slate-200">Registered Users</h2>
          {isLoading ? (
            <LoadingSkeleton rows={3} />
          ) : (
            <div className="space-y-2">
              {users?.map((u) => (
                <div key={u.id} className="flex items-center justify-between rounded-lg border border-slate-800 px-3 py-2 text-xs">
                  <div>
                    <div className="font-medium text-slate-200">{u.full_name}</div>
                    <div className="text-slate-400">{u.email}</div>
                  </div>
                  <StatusBadge status={u.role} />
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-3 text-sm font-semibold text-slate-200">Recent Audit Events</h2>
            <div className="max-h-56 space-y-1.5 overflow-y-auto text-xs">
              {auditLogs?.map((a) => (
                <div key={a.id} className="flex justify-between rounded border border-slate-800/80 px-2.5 py-1.5">
                  <span className="font-mono text-teal-300">{a.action}</span>
                  <span className="text-slate-400">{a.resource_type}</span>
                </div>
              ))}
            </div>
          </div>

          {sysInfo && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <h2 className="mb-2 text-sm font-semibold text-slate-200">Runtime Configuration</h2>
              <pre className="text-xs text-slate-300">{JSON.stringify(sysInfo, null, 2)}</pre>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
