import React from 'react';

export default function Sidebar({ activeTab, setActiveTab }) {
  const navItems = [
    { id: 'dashboard', label: 'Dashboard', icon: '📊' },
    { id: 'comparison', label: '4-Model Comparison', icon: '⚖️' },
    { id: 'predict', label: 'Severity Prediction', icon: '⚡' },
    { id: 'image', label: 'Road Hazard & Grad-CAM', icon: '📷' },
    { id: 'academic', label: 'Review 1 Rubric & Defense', icon: '🎓' }
  ];

  return (
    <aside className="w-64 bg-slate-950 border-r border-slate-800 p-6 flex flex-col justify-between">
      <div>
        <div className="flex items-center gap-3 mb-8">
          <div className="w-10 h-10 rounded-lg bg-sky-500 flex items-center justify-center text-xl shadow-lg shadow-sky-500/20">
            🚗
          </div>
          <div>
            <h1 className="font-bold text-slate-100 text-lg tracking-tight">RoadSafe AI</h1>
            <p className="text-xs text-sky-400 font-mono">HAKA Architecture</p>
          </div>
        </div>

        <nav className="space-y-1">
          {navItems.map(item => (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              className={`w-full flex items-center gap-3 px-4 py-2.5 rounded-lg text-sm font-medium transition-all ${
                activeTab === item.id
                  ? 'bg-sky-500/15 text-sky-400 border border-sky-500/30'
                  : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
              }`}
            >
              <span>{item.icon}</span>
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
      </div>

      <div className="p-4 rounded-lg bg-slate-900/60 border border-slate-800 text-xs text-slate-400">
        <p className="font-semibold text-slate-200">Review 1 Deliverable</p>
        <p className="mt-1">Pavan M &bull; Atria Institute of Technology</p>
      </div>
    </aside>
  );
}
