import React, { useEffect, useState } from "react";
import { DEMO_SCENARIOS, nextDemoMessages } from "@/lib/demo-scenarios";
import type { Message } from "@/lib/types";

interface SuggestedMessagesProps {
  scenarioId: string;
  messages: Message[];
  onSelect: (text: string) => void;
  onNewConversation: () => void;
}

/** Tappable next messages. They wait until the last reply has been written out. */
export const SuggestedMessages: React.FC<SuggestedMessagesProps> = ({
  scenarioId, messages, onSelect, onNewConversation,
}) => {
  const last = messages[messages.length - 1];
  const [shownFor, setShownFor] = useState<string | null>(null);

  useEffect(() => {
    if (!last || last.role !== "assistant" || last.isTyping) return;
    const step = Math.max(2, Math.ceil(last.content.length / 85));
    const wait = last.isRevealing ? Math.ceil(last.content.length / step) * 30 + 100 : 100;
    const timer = window.setTimeout(() => setShownFor(last.id), wait);
    return () => window.clearTimeout(timer);
  }, [last]);

  if (!last || shownFor !== last.id) return null;
  const sent = messages.filter((message) => message.role === "user").map((message) => message.content);
  const choices = nextDemoMessages(scenarioId, sent);
  const scenario = DEMO_SCENARIOS.find((item) => item.id === scenarioId);
  const done = scenario ? scenario.messages.filter((text) => sent.includes(text)).length : 0;

  return (
    <div className="flex flex-col items-end gap-2" aria-label="Suggested messages">
      <p className="text-xs text-mono-500">
        {choices.length ? `Tap to reply · ${done} of ${scenario?.messages.length}` : "End of this topic"}
      </p>
      {choices.map((text) => (
        <button
          key={text}
          type="button"
          onClick={() => onSelect(text)}
          className="min-h-[44px] max-w-[90%] sm:max-w-[70%] text-left text-sm leading-snug px-4 py-2.5 rounded-2xl rounded-tr-sm border border-mono-400 bg-white text-mono-900 hover:border-black hover:bg-mono-50 transition-colors"
        >
          {text}
        </button>
      ))}
      {!choices.length && (
        <button
          type="button"
          onClick={onNewConversation}
          className="min-h-[44px] px-4 py-2.5 rounded-2xl bg-black text-white text-sm font-medium hover:bg-mono-800"
        >
          Choose another topic
        </button>
      )}
    </div>
  );
};
