import React from "react";

interface StatusIndicatorProps {
  status: "ready" | "connecting" | "unavailable";
  label?: string;
}

export const StatusIndicator: React.FC<StatusIndicatorProps> = ({
  status,
  label,
}) => {
  const getStatusDisplay = () => {
    switch (status) {
      case "ready":
        return {
          prefix: label ? "" : "MODEL ", text: label || "READY",
          dotClass: "bg-black",
          containerClass: "border-mono-300 bg-mono-100 text-mono-900",
        };
      case "connecting":
        return {
          prefix: "", text: label || "LOADING",
          dotClass: "bg-mono-500 animate-pulse",
          containerClass: "border-mono-200 bg-mono-50 text-mono-700",
        };
      case "unavailable":
      default:
        return {
          prefix: label ? "" : "MODEL ", text: label || "OFFLINE",
          dotClass: "border-2 border-mono-500 bg-transparent",
          containerClass: "border-mono-200 bg-mono-50 text-mono-600",
        };
    }
  };

  const current = getStatusDisplay();

  return (
    <div
      className={`inline-flex items-center shrink-0 whitespace-nowrap gap-2 px-2.5 sm:px-3 py-1 text-[11px] sm:text-xs font-semibold tracking-wider uppercase rounded-full border transition-all ${current.containerClass}`}
      role="status"
    >
      <span className={`w-2 h-2 shrink-0 rounded-full ${current.dotClass}`} />
      <span><span className="hidden min-[430px]:inline">{current.prefix}</span>{current.text}</span>
    </div>
  );
};
