import React from "react";

function renderInline(text: string): React.ReactNode[] {
  const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code key={idx} className="rounded bg-[#172633] px-1.5 py-0.5 font-mono text-[11px] text-[#E04F45]">
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={idx} className="font-semibold text-[#F2F4F5]">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("*") && part.endsWith("*")) {
      return (
        <em key={idx} className="italic text-[#F2F4F5]/90">
          {part.slice(1, -1)}
        </em>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

export function MarkdownViewer({ content, isRaw = false }: { content: string; isRaw?: boolean }) {
  if (isRaw) {
    return (
      <pre className="max-h-[480px] overflow-auto whitespace-pre-wrap font-mono text-xs leading-relaxed text-[#A7B1BA]">
        {content}
      </pre>
    );
  }

  const lines = content.split(/\r?\n/);
  return (
    <div className="max-h-[480px] space-y-2.5 overflow-auto pr-2 text-xs leading-relaxed text-[#A7B1BA]">
      {lines.map((line, i) => {
        const t = line.trim();
        if (!t) return <div key={i} className="h-1" />;
        if (t === "---") return <hr key={i} className="border-[#253A4D]" />;
        if (t.startsWith("### ")) {
          return <h3 key={i} className="pt-2 text-sm font-semibold text-[#F2F4F5]">{renderInline(t.slice(4))}</h3>;
        }
        if (t.startsWith("## ")) {
          return <h2 key={i} className="border-b border-[#253A4D] pb-1 pt-3 text-base font-semibold text-[#F2F4F5]">{renderInline(t.slice(3))}</h2>;
        }
        if (t.startsWith("# ")) {
          return <h1 key={i} className="text-lg font-bold text-[#F2F4F5]">{renderInline(t.slice(2))}</h1>;
        }
        if (/^[-*]\s+/.test(t)) {
          return (
            <div key={i} className="flex gap-2 pl-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#E04F45]" />
              <div>{renderInline(t.replace(/^[-*]\s+/, ""))}</div>
            </div>
          );
        }
        if (/^\d+\.\s+/.test(t)) {
          const num = t.match(/^(\d+\.)\s+/)?.[1] || "";
          return (
            <div key={i} className="flex gap-2 pl-2">
              <span className="font-mono font-semibold text-[#E04F45]">{num}</span>
              <div>{renderInline(t.replace(/^\d+\.\s+/, ""))}</div>
            </div>
          );
        }
        return <p key={i}>{renderInline(t)}</p>;
      })}
    </div>
  );
}
