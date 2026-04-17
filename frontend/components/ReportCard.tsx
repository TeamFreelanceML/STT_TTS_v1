"use client";

import React, { useState, useRef } from "react";
import { Play, Pause, Mic, RotateCcw } from "lucide-react";
import type { EvaluationResult, EvaluationWord } from "@/hooks/useEvaluation";

// ---------------------------------------------------------------------------
// Component: WordResult
// ---------------------------------------------------------------------------

function WordResult({ item }: { item: EvaluationWord }) {
  const getStatusStyles = () => {
    switch (item.status) {
      case "correct":
        return "text-emerald-400 font-medium";
      case "mispronounced":
        return "text-amber-400 underline decoration-amber-500/50 decoration-2 underline-offset-4";
      case "skipped":
        return "text-white/20 line-through decoration-white/30";
      default:
        return "text-white/60";
    }
  };

  return (
    <span className={`inline-block mr-2 mb-1 px-1 rounded transition-colors duration-300 ${getStatusStyles()}`}>
      {item.word}
    </span>
  );
}

// ---------------------------------------------------------------------------
// Component: MetricCard
// ---------------------------------------------------------------------------

function MetricCard({ 
  label, 
  value, 
  subLabel, 
  variant = "default" 
}: { 
  label: string; 
  value: string | number; 
  subLabel?: string;
  variant?: "default" | "highlight";
}) {
  return (
    <div className={`glass-card p-6 flex flex-col items-center justify-center text-center ${variant === "highlight" ? "border-amber-500/30 bg-amber-500/5" : ""}`}>
      <span className="text-xs text-white/30 uppercase tracking-widest mb-1">{label}</span>
      <span className={`text-4xl font-bold tracking-tight mb-0.5 ${variant === "highlight" ? "text-amber-400" : "text-white/90"}`}>
        {value}
      </span>
      {subLabel && <span className="text-[10px] text-white/20 uppercase tracking-tighter">{subLabel}</span>}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Component: ReportCard (Main Export)
// ---------------------------------------------------------------------------

interface ReportCardProps {
  data: EvaluationResult | null;
  isVisible: boolean;
  onRestart: () => void;
}

export default function ReportCard({ data, isVisible, onRestart }: ReportCardProps) {
  const [isPlaying, setIsPlaying] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  if (!isVisible || !data) return null;

  const togglePlay = () => {
    if (!audioRef.current) return;
    if (isPlaying) {
      audioRef.current.pause();
    } else {
      audioRef.current.play();
    }
    setIsPlaying(!isPlaying);
  };

  const recordingUrl = data.recording_url as string | undefined;

  return (
    <div className="absolute inset-0 z-50 overflow-y-auto bg-slate-950/95 backdrop-blur-xl animate-[fade-in_0.5s_ease-out]">
      <div className="max-w-4xl mx-auto px-6 py-16 flex flex-col items-center">
        
        {/* --- Header Section --- */}
        <div className="text-center mb-10">
          <h2 className="text-3xl font-bold tracking-tight text-white mb-2">Reading Report Card</h2>
          <p className="text-white/40 max-w-md mx-auto text-sm">
            Our AI Judge has analyzed your pronunciation, fluency, and accuracy. 
          </p>
        </div>

        {/* --- NEW: Voice Review Section --- */}
        {recordingUrl && (
          <div className="w-full max-w-2xl bg-blue-500/5 border border-blue-500/20 rounded-2xl p-6 mb-12 flex items-center justify-between group hover:bg-blue-500/10 transition-colors">
            <div className="flex items-center gap-4">
              <div className="w-12 h-12 rounded-full bg-blue-600 flex items-center justify-center shadow-lg shadow-blue-500/20">
                <Mic className="w-5 h-5 text-white" />
              </div>
              <div className="flex flex-col">
                <span className="text-xs font-bold text-blue-400 uppercase tracking-widest">Voice Review</span>
                <span className="text-sm text-white/70">Listen to your recording</span>
              </div>
            </div>

            <audio 
               ref={audioRef} 
               src={recordingUrl} 
               onEnded={() => setIsPlaying(false)} 
               onPause={() => setIsPlaying(false)}
               onPlay={() => setIsPlaying(true)}
            />

            <button 
              onClick={togglePlay}
              className="flex items-center gap-2 px-6 py-3 bg-blue-600 hover:bg-blue-500 text-white rounded-full font-bold text-xs uppercase tracking-widest transition-all active:scale-95 shadow-lg shadow-blue-600/20"
            >
              {isPlaying ? (
                <><Pause className="w-4 h-4" /> Stop</>
              ) : (
                <><Play className="w-4 h-4" /> Play Recording</>
              )}
            </button>
          </div>
        )}

        {/* --- Scores Section --- */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 w-full mb-12">
          <MetricCard 
            label="Accuracy" 
            value={`${data.accuracy_score ?? 0}%`} 
            subLabel={`${data.correct_words ?? 0} / ${data.total_words ?? 0} words`}
          />
          <MetricCard 
            label="Fluency" 
            value={`${data.fluency_score ?? 0}%`} 
            variant="highlight"
            subLabel="Pacing & Smoothness"
          />
          <MetricCard 
            label="Pace" 
            value={data.wpm ?? 0} 
            subLabel="Words Per Minute"
          />
        </div>

        {/* --- Word Breakdown Section --- */}
        <div className="w-full glass-card p-8 mb-12">
          <h3 className="text-xs font-semibold text-white/30 uppercase tracking-[0.2em] mb-8 pb-4 border-b border-white/5 text-center">
            Word-by-Word Analysis
          </h3>
          <div className="flex flex-wrap items-baseline justify-center text-xl leading-relaxed max-w-2xl mx-auto">
            {(data.word_map || []).map((item, idx) => (
              <WordResult key={`${item.word}-${idx}`} item={item} />
            ))}
          </div>
          
          <div className="mt-12 pt-8 border-t border-white/5 flex flex-wrap justify-center gap-8 text-[10px] uppercase tracking-widest text-white/20">
             <div className="flex items-center gap-2">
               <div className="w-2 h-2 rounded-full bg-emerald-400" />
               Correct
             </div>
             <div className="flex items-center gap-2">
               <div className="w-2 h-2 rounded-full bg-amber-400" />
               Mispronounced
             </div>
             <div className="flex items-center gap-2">
               <div className="w-2 h-2 rounded-full border border-white/20 bg-slate-800 line-through" />
               Skipped / Missed
             </div>
          </div>
        </div>

        {/* --- Actions --- */}
        <div className="flex flex-col items-center gap-4">
          <button 
            onClick={() => {
              if (audioRef.current) audioRef.current.pause();
              onRestart();
            }}
            className="flex items-center gap-3 px-10 py-4 bg-white text-slate-950 font-black rounded-full hover:bg-white/90 transition-all active:scale-95 text-xs uppercase tracking-widest shadow-xl shadow-white/5"
          >
            <RotateCcw className="w-4 h-4" />
            Try Another Reading
          </button>
          <span className="text-[10px] text-white/20 uppercase tracking-widest">
            Results provided by Neural Whisper Core
          </span>
        </div>

      </div>
    </div>
  );
}
