import { useAuth } from "../lib/auth";
import { PageHeader, StatusBadge } from "../components/UiPrimitives";

export function SettingsPage() {
  const { user } = useAuth();
  return (
    <div className="space-y-6">
      <PageHeader title="Profile &amp; Settings" subtitle="Account identity, role permissions, and session details." />
      <div className="rs-card max-w-xl space-y-3 p-5 text-sm">
        <div className="flex justify-between border-b border-[#253A4D] pb-2">
          <span className="text-[#A7B1BA]">Full Name</span>
          <span className="font-medium text-[#F2F4F5]">{user?.full_name}</span>
        </div>
        <div className="flex justify-between border-b border-[#253A4D] pb-2">
          <span className="text-[#A7B1BA]">Email</span>
          <span className="font-medium text-[#F2F4F5]">{user?.email}</span>
        </div>
        <div className="flex justify-between border-b border-[#253A4D] pb-2">
          <span className="text-[#A7B1BA]">Assigned Role</span>
          <StatusBadge status={user?.role || "VIEWER"} />
        </div>
        <div className="flex justify-between">
          <span className="text-[#A7B1BA]">Account Status</span>
          <StatusBadge status={user?.is_active ? "ACTIVE" : "INACTIVE"} />
        </div>
      </div>
    </div>
  );
}
