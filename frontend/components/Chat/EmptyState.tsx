import React from "react";
import { APP_NAME } from "@/lib/config";
import { DEMO_SCENARIOS, type DemoScenario } from "@/lib/demo-scenarios";

interface EmptyStateProps {
  onStartScenario: (scenario: DemoScenario) => void;
}

export const EmptyState: React.FC<EmptyStateProps> = ({ onStartScenario }) => {
  return (
    <div className="w-full max-w-3xl m-auto py-4 sm:py-8 short:py-2">
      <div className="text-center">
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-widest text-black uppercase mb-1.5 sm:mb-2">
          {APP_NAME}
        </h1>
        <h2 className="text-base sm:text-lg font-normal text-mono-800 mb-1.5">
          A space to express what you&apos;re feeling.
        </h2>
        <p className="text-sm text-mono-600 leading-relaxed mb-5 sm:mb-7 short:mb-3">
          Write your own message, or choose a topic and tap your way through a conversation.
        </p>
      </div>

      <div className="grid grid-cols-2 gap-2 sm:gap-3">
        {DEMO_SCENARIOS.map((scenario) => (
          <button
            key={scenario.id}
            type="button"
            onClick={() => onStartScenario(scenario)}
            className="min-h-[56px] text-left py-2.5 px-3 sm:px-4 sm:py-3 rounded-xl border border-mono-300 bg-white hover:border-black hover:bg-mono-50 transition-colors shadow-sm"
          >
            <span className="block text-sm font-semibold text-mono-900 leading-snug">{scenario.title}</span>
            <span className="hidden sm:block mt-1 text-xs text-mono-600 leading-snug">{scenario.note ?? scenario.messages[0]}</span>
          </button>
        ))}
      </div>
    </div>
  );
};
