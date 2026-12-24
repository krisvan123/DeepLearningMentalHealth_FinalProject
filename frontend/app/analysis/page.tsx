"use client";

import React, { useState } from "react";
import Link from "next/link";
import { ArrowLeft, Activity, Loader2, Play, ShieldCheck } from "lucide-react";
import { analyzeTextWithModel, type ResearchPrediction } from "@/lib/browser-inference";
import { needsCrisisSupport } from "@/lib/safety";

/** Plain-language reading of each dataset label. Describes the text, never the person. */
const meanings: Record<string, { meaning: string; next: string }> = {
  Anxiety: { meaning: "The wording is similar to posts about worry, nervousness or fear.",
    next: "If worry often gets in the way of study, sleep or daily life, talking to a counselor can help." },
  Depression: { meaning: "The wording is similar to posts about sadness, tiredness or losing interest in things.",
    next: "If this feeling has lasted for a while, consider telling someone you trust or a counselor." },
  Normal: { meaning: "The wording is similar to everyday posts that are not about emotional distress.",
    next: "This does not prove that everything is fine. If something feels heavy, you can still ask for help." },
  Suicidal: { meaning: "The wording is similar to posts about wanting to die or giving up on life.",
    next: "If this is about you or someone you know, please contact someone now. You do not have to handle it alone." },
};

const examples = [
  "I feel nervous before a school presentation.",
  "I had a normal day and visited the library.",
  "Hello, how are you?",
];

export default function AnalysisPage() {
  const [input, setInput] = useState("");
  const [result, setResult] = useState<ResearchPrediction | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  async function analyze(event: React.FormEvent) {
    event.preventDefault();
    if (loading || !input.trim()) return;
    setLoading(true); setResult(null); setError("");
    try {
      setResult(await analyzeTextWithModel(input.trim()));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not run the model. Try again.");
    } finally { setLoading(false); }
  }
  return (
    <main className="min-h-[100dvh] bg-white text-mono-900">
      <div className="mx-auto max-w-5xl px-4 sm:px-8 py-5 sm:py-12 space-y-7 sm:space-y-9">
        <nav className="flex items-center justify-between gap-3 text-sm" aria-label="Research navigation">
          <Link href="/" className="inline-flex items-center gap-2 min-h-[44px] text-mono-600 hover:text-black"><ArrowLeft className="w-4 h-4" /> Back to MindCare</Link>
          <Link href="/research" className="inline-flex items-center min-h-[44px] underline underline-offset-4 font-semibold">Dataset &amp; results</Link>
        </nav>
        <header className="space-y-3 max-w-3xl">
          <div className="inline-flex items-center gap-2 text-xs uppercase tracking-widest text-mono-500"><Activity className="w-4 h-4" /> Deep Learning Laboratory</div>
          <h1 className="font-bold text-3xl sm:text-4xl tracking-tight">Model Analysis</h1>
          <p className="text-mono-600 leading-relaxed">Test the English-language <strong>4-class Transformer</strong> directly in your browser. Unlike the chat page, this laboratory always calls the neural network: no greeting or response rules can replace the prediction.</p>
        </header>
        <form onSubmit={analyze} className="rounded-2xl border border-mono-200 shadow-sm p-4 sm:p-6 space-y-4">
          <label htmlFor="analysis-input" className="block font-semibold text-sm">Text to classify (research only)</label>
          <textarea id="analysis-input" value={input} onChange={event => {setInput(event.target.value);setResult(null);}} maxLength={4000} rows={4}
            placeholder="Write a sample sentence…" className="w-full rounded-xl border border-mono-300 px-4 py-3 text-base lg:text-sm resize-y focus:outline-none focus:ring-2 focus:ring-mono-700" />
          <div className="flex gap-2 flex-wrap" aria-label="Test sample sentences">
            {examples.map((example,index)=><button type="button" key={index} onClick={()=>{setInput(example);setResult(null);}}
              className="rounded-full border border-mono-200 bg-mono-50 text-mono-700 px-4 min-h-[44px] text-sm hover:border-mono-500">Example {index+1}</button>)}
          </div>
          <button type="submit" disabled={!input.trim()||loading}
            className="w-full sm:w-auto min-h-[44px] inline-flex items-center justify-center gap-2 rounded-xl bg-mono-900 text-white px-5 py-2.5 text-sm font-semibold disabled:opacity-40">
            {loading?<Loader2 className="w-4 h-4 animate-spin"/>:<Play className="w-4 h-4"/>}
            {loading?"Running on-device inference…":"Run Transformer"}
          </button>
          <p className="text-xs text-mono-500">Model weights are downloaded as static files and inference runs on your device. Do not enter identifying or sensitive personal details for a classroom demonstration.</p>
        </form>
        <section aria-live="polite" className="space-y-5">
          {error && <div role="alert" className="rounded-xl border border-mono-300 bg-mono-50 p-4 text-sm">Model unavailable: {error}. Confirm that the model assets have been deployed and reload the page.</div>}
          {result && (
            <div className="rounded-2xl border border-mono-200 p-4 sm:p-6 space-y-5">
              <div className="flex flex-wrap gap-3 justify-between items-start">
                <div className="space-y-1">
                  <p className="text-xs text-mono-500 uppercase tracking-wide">Top predicted text category</p>
                  <h2 className="font-semibold text-2xl">{result.predictedClass}</h2>
                  <p className="text-sm text-mono-600">Highest score: {(result.topScore*100).toFixed(1)}% {result.belowThreshold?"(too low to be sure)":""}</p>
                </div>
                <span className="text-xs rounded-full border border-mono-200 px-3 py-1.5">{result.latencyMs.toFixed(0)} ms inference</span>
              </div>
              <div className="rounded-xl bg-mono-50 border border-mono-200 p-4 space-y-3 text-sm leading-relaxed">
                <h3 className="font-semibold">What does this mean?</h3>
                {result.belowThreshold
                  ? <p>The model is <strong>not sure</strong> about this text, so please do not rely on the category above. Try writing one or two more sentences.</p>
                  : <><p>{meanings[result.predictedClass]?.meaning}</p><p>{meanings[result.predictedClass]?.next}</p></>}
                <p className="text-mono-600">The percentages show how similar the text is to each group of example posts. They describe <strong>the text, not you</strong>, and they are not a diagnosis.</p>
              </div>
              {(result.predictedClass === "Suicidal" || needsCrisisSupport(input)) && (
                <div role="note" className="rounded-xl border-2 border-black p-4 space-y-1 text-sm">
                  <h3 className="font-semibold">Support you can contact now</h3>
                  <p>Indonesia: call <a href="tel:119" className="font-bold underline">119</a>, then choose extension <strong>8</strong> (<a href="https://www.healing119.id/" target="_blank" rel="noopener noreferrer" className="underline">Healing119.id</a>)</p>
                  <p>Other countries: <a href="https://findahelpline.com" target="_blank" rel="noopener noreferrer" className="font-bold underline">findahelpline.com</a></p>
                </div>
              )}
              <h3 className="font-semibold text-sm">Score for each category</h3>
              <div className="space-y-3">
                {result.scores.map(item=>(
                  <div key={item.label} className="space-y-1">
                    <div className="flex justify-between text-sm gap-4">
                      <span>{item.label}</span><span className="tabular-nums text-mono-700">{(item.score*100).toFixed(2)}%</span>
                    </div>
                    <div className="h-2 rounded-full bg-mono-100 overflow-hidden">
                      <div style={{width:`${Math.max(0,Math.min(100,item.score*100))}%`}} className="bg-mono-800 h-full rounded-full" />
                    </div>
                  </div>
                ))}
              </div>
              <p className="text-xs text-mono-500">Scores are calibrated on this project's validation texts only. They are <strong>not</strong> percentages of having a health condition, clinical confidence, or proof of individual safety. The model was not independently evaluated for clinical use or Indonesian-language performance.</p>
            </div>
          )}
        </section>
        <footer className="border-t border-mono-200 pt-5 flex gap-2 text-xs text-mono-500"><ShieldCheck className="w-4 h-4 shrink-0" /> For coursework demonstrations only — not a medical assessment or a substitute for professional help.</footer>
      </div>
    </main>
  );
}
