import { Link } from "react-router-dom";

export function Footer() {
  return (
    <footer className="border-t border-zinc-900 bg-zinc-950 py-12 text-xs text-zinc-400">
      <div className="mx-auto flex max-w-7xl flex-col justify-between gap-8 px-4 sm:flex-row lg:px-8">
        <div className="max-w-md space-y-2">
          <div className="text-sm font-bold tracking-wider uppercase text-white">
            RoadSafe <span className="text-red-500">AI</span>
          </div>
          <p>
            Intelligent Road Accident Severity Prediction and Visual Analysis System (HAKA Research Prototype).
          </p>
          <p className="text-[11px] text-zinc-500">
            Academic research and decision-support prototype. Does not prevent accidents, replace emergency
            services, or guarantee real-world outcomes.
          </p>
        </div>

        <div className="flex flex-wrap gap-8">
          <div className="space-y-2">
            <div className="font-semibold uppercase tracking-wider text-zinc-200">Platform</div>
            <div className="flex flex-col space-y-1.5">
              <Link to="/dashboard" className="hover:text-white">Dashboard</Link>
              <Link to="/images" className="hover:text-white">Image Analysis</Link>
              <Link to="/login" className="hover:text-white">Sign In</Link>
            </div>
          </div>
          <div className="space-y-2">
            <div className="font-semibold uppercase tracking-wider text-zinc-200">Research &amp; Code</div>
            <div className="flex flex-col space-y-1.5">
              <Link to="/research" className="hover:text-white">Literature Review</Link>
              <a
                href="https://github.com/pavan-19-m/RoadSafe-AI"
                target="_blank"
                rel="noreferrer"
                className="hover:text-white"
              >
                GitHub Repository
              </a>
            </div>
          </div>
        </div>
      </div>
    </footer>
  );
}
