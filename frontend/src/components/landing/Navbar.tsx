import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Menu, X } from "lucide-react";

export function Navbar() {
  const [scrolled, setScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 36);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const links = [
    { label: "Platform", href: "#platform" },
    { label: "Technology", href: "#capabilities" },
    { label: "Research", href: "#research" },
    { label: "About", href: "#problem" },
  ];

  return (
    <header
      className={`fixed inset-x-0 top-0 z-50 transition-colors duration-300 ${
        scrolled
          ? "border-b border-zinc-800/80 bg-zinc-950/90 backdrop-blur-md"
          : "bg-transparent"
      }`}
    >
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 lg:px-8">
        <Link to="/" className="flex items-center gap-2.5 focus:outline-none focus:ring-2 focus:ring-red-600 rounded">
          <span className="inline-block h-2.5 w-2.5 rounded-full bg-red-600" />
          <span className="text-sm font-bold tracking-wider uppercase text-white">
            RoadSafe <span className="text-red-500">AI</span>
          </span>
        </Link>

        <nav className="hidden items-center gap-8 text-xs font-medium tracking-wide uppercase text-zinc-400 md:flex" aria-label="Landing navigation">
          {links.map((l) =>
            l.label === "Research" ? (
              <Link key={l.label} to="/research" className="transition-colors hover:text-white focus:text-white focus:outline-none">
                {l.label}
              </Link>
            ) : (
              <a key={l.label} href={l.href} className="transition-colors hover:text-white focus:text-white focus:outline-none">
                {l.label}
              </a>
            )
          )}
        </nav>

        <div className="hidden items-center gap-3 md:flex">
          <Link
            to="/login"
            className="px-3 py-1.5 text-xs font-medium text-zinc-300 transition-colors hover:text-white"
          >
            Sign In
          </Link>
          <Link
            to="/dashboard"
            className="rounded-md bg-red-600 px-4 py-2 text-xs font-semibold tracking-wide text-white transition-colors hover:bg-red-500 focus:outline-none focus:ring-2 focus:ring-red-500"
          >
            Launch Platform
          </Link>
        </div>

        <button
          type="button"
          className="rounded-md border border-zinc-800 p-2 text-zinc-300 md:hidden"
          onClick={() => setMobileOpen((v) => !v)}
          aria-label="Toggle navigation menu"
        >
          {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
        </button>
      </div>

      {mobileOpen && (
        <div className="border-b border-zinc-800 bg-zinc-950/95 px-4 py-4 md:hidden">
          <div className="flex flex-col space-y-3 text-xs font-medium uppercase tracking-wider text-zinc-300">
            {links.map((l) => (
              <a key={l.label} href={l.href} onClick={() => setMobileOpen(false)} className="py-1 hover:text-white">
                {l.label}
              </a>
            ))}
            <Link to="/login" onClick={() => setMobileOpen(false)} className="py-1 hover:text-white">
              Sign In
            </Link>
            <Link
              to="/dashboard"
              onClick={() => setMobileOpen(false)}
              className="rounded-md bg-red-600 px-4 py-2 text-center font-semibold text-white"
            >
              Launch Platform
            </Link>
          </div>
        </div>
      )}
    </header>
  );
}
