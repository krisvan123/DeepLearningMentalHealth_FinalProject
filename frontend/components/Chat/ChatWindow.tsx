import React, { useRef, useEffect } from "react";
import { Message } from "@/lib/types";
import { ChatMessage } from "./ChatMessage";
import { EmptyState } from "./EmptyState";
import { SuggestedMessages } from "./SuggestedMessages";
import type { DemoScenario } from "@/lib/demo-scenarios";

interface ChatWindowProps {
  messages: Message[];
  isLoading: boolean;
  scenarioId: string | null;
  onStartScenario: (scenario: DemoScenario) => void;
  onSelectPrompt: (prompt: string) => void;
  onNewConversation: () => void;
  developerMode?: boolean;
}

export const ChatWindow: React.FC<ChatWindowProps> = ({
  messages,
  isLoading,
  scenarioId,
  onStartScenario,
  onSelectPrompt,
  onNewConversation,
  developerMode = false,
}) => {
  const bottomRef = useRef<HTMLDivElement>(null);
  const scrollerRef = useRef<HTMLDivElement>(null);
  const conversationRef = useRef<HTMLDivElement>(null);
  // Follow the newest message until the reader scrolls up.
  const following = useRef(true);

  useEffect(() => {
    // Scroll only the chat pane. scrollIntoView() can scroll the page
    // itself and push the input composer offscreen on mobile browsers.
    const scroller = scrollerRef.current;
    following.current = true;
    if (scroller) scroller.scrollTo({ top: scroller.scrollHeight, behavior: "auto" });
  }, [messages]);

  // When the assistant gradually reveals text, the bubble grows without
  // changing the messages array. Follow that growth only if the user is near
  // the bottom; never pull them away from earlier messages they're reading.
  useEffect(() => {
    const scroller = scrollerRef.current;
    const conversation = conversationRef.current;
    if (!scroller || !conversation || typeof ResizeObserver === "undefined") return;

    const observer = new ResizeObserver(() => {
      if (following.current) scroller.scrollTo({ top: scroller.scrollHeight, behavior: "auto" });
    });
    // Growing content also fires scroll events, so only an upward move stops following.
    let lastTop = scroller.scrollTop;
    const onScroll = () => {
      const distance = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
      if (distance <= 140) following.current = true;
      else if (scroller.scrollTop < lastTop) following.current = false;
      lastTop = scroller.scrollTop;
    };
    observer.observe(conversation);
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      observer.disconnect();
      scroller.removeEventListener("scroll", onScroll);
    };
  }, [messages.length]);

  if (messages.length === 0) {
    return (
      <div className="flex-1 min-h-0 min-w-0 flex px-3 sm:px-8 overflow-y-auto">
        <EmptyState onStartScenario={onStartScenario} />
      </div>
    );
  }

  return (
    <div ref={scrollerRef} className="flex-1 min-h-0 min-w-0 overflow-y-auto overscroll-contain px-3 sm:px-8 py-4 sm:py-6">
      <div ref={conversationRef} className="max-w-[850px] w-full mx-auto space-y-5 sm:space-y-6">
        {messages.map((msg) => (
          <ChatMessage
            key={msg.id}
            message={msg}
            developerMode={developerMode}
          />
        ))}
        {scenarioId && !isLoading && (
          <SuggestedMessages
            scenarioId={scenarioId}
            messages={messages}
            onSelect={onSelectPrompt}
            onNewConversation={onNewConversation}
          />
        )}
        <div ref={bottomRef} className="h-4" />
      </div>
    </div>
  );
};
