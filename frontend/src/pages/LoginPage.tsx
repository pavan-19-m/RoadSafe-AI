import React, { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { Brain, Lock, Mail } from "lucide-react";
import { useAuth } from "../lib/auth";
import { apiRequest, ApiError } from "../lib/api";
import { ErrorAlert } from "../components/UiPrimitives";

export function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [mode, setMode] = useState<"login" | "register" | "forgot" | "reset">("login");
  const [email, setEmail] = useState("admin@roadsafe.ai");
  const [password, setPassword] = useState("Admin@12345");
  const [fullName, setFullName] = useState("");
  const [resetToken, setResetToken] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const from = (location.state as { from?: { pathname: string } })?.from?.pathname || "/dashboard";

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    setSubmitting(true);
    try {
      if (mode === "login") {
        await login(email, password);
        navigate(from, { replace: true });
      } else if (mode === "register") {
        await apiRequest("/auth/register", {
          method: "POST",
          body: JSON.stringify({ email, full_name: fullName, password }),
        });
        setNotice("Account created with VIEWER role. You may now sign in.");
        setMode("login");
      } else if (mode === "forgot") {
        const res = await apiRequest<{ message: string; dev_reset_token?: string }>("/auth/forgot-password", {
          method: "POST",
          body: JSON.stringify({ email }),
        });
        setNotice(res.dev_reset_token ? `${res.message} Dev token: ${res.dev_reset_token}` : res.message);
        if (res.dev_reset_token) setResetToken(res.dev_reset_token);
        setMode("reset");
      } else if (mode === "reset") {
        await apiRequest("/auth/reset-password", {
          method: "POST",
          body: JSON.stringify({ token: resetToken, new_password: password }),
        });
        setNotice("Password reset complete. Sign in with your new password.");
        setMode("login");
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Authentication request failed");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-slate-950 p-4">
      <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-xl">
        <div className="mb-6 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-500/15 text-teal-400">
            <Brain className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-semibold text-slate-100">RoadSafe AI</h1>
            <p className="text-xs text-slate-400">HAKA Accident Severity &amp; Visual Analysis</p>
          </div>
        </div>

        {error && <div className="mb-4"><ErrorAlert message={error} /></div>}
        {notice && (
          <div className="mb-4 rounded-lg border border-teal-500/30 bg-teal-500/10 p-3 text-xs text-teal-200">
            {notice}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          {mode === "register" && (
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">Full Name</label>
              <input
                type="text"
                required
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-teal-500 focus:outline-none"
              />
            </div>
          )}

          {mode !== "reset" && (
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">Email</label>
              <div className="relative">
                <Mail className="absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 pl-9 pr-3 py-2 text-sm text-slate-100 focus:border-teal-500 focus:outline-none"
                />
              </div>
            </div>
          )}

          {mode === "reset" && (
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">Reset Token</label>
              <input
                type="text"
                required
                value={resetToken}
                onChange={(e) => setResetToken(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-teal-500 focus:outline-none"
              />
            </div>
          )}

          {mode !== "forgot" && (
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                {mode === "reset" ? "New Password" : "Password"}
              </label>
              <div className="relative">
                <Lock className="absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
                <input
                  type="password"
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 pl-9 pr-3 py-2 text-sm text-slate-100 focus:border-teal-500 focus:outline-none"
                />
              </div>
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="w-full rounded-lg bg-teal-600 py-2 text-sm font-semibold text-white hover:bg-teal-500 disabled:opacity-50"
          >
            {submitting
              ? "Processing..."
              : mode === "login"
              ? "Sign In"
              : mode === "register"
              ? "Create Account"
              : mode === "forgot"
              ? "Request Reset Token"
              : "Update Password"}
          </button>
        </form>

        <div className="mt-4 flex flex-wrap justify-between gap-2 text-xs text-slate-400">
          {mode !== "login" ? (
            <button type="button" onClick={() => setMode("login")} className="hover:text-teal-400">
              Back to Sign In
            </button>
          ) : (
            <>
              <button type="button" onClick={() => setMode("register")} className="hover:text-teal-400">
                Register Account
              </button>
              <button type="button" onClick={() => setMode("forgot")} className="hover:text-teal-400">
                Forgot Password?
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
