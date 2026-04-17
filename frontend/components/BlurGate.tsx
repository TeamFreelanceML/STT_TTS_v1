// =============================================================================
// BlurGate.tsx - Visibility Gate Component (Optimized for Low-Spec PCs)
// =============================================================================
// Controls focus and highlighting with surgical memoization to prevent
// UI thread lag during high-frequency AI updates.
// =============================================================================

"use client";

import React, { useMemo, memo } from "react";
import type { Story, ReadingCursor, Word as WordType, Chunk, Sentence } from "@/lib/types";

interface BlurGateProps {
  story: Story;
  cursor: ReadingCursor;
}

// ── HELPERS (Static) ────────────────────────────────────────────────────────

function getParagraphDistance(paragraphIndex: number, cursor: ReadingCursor): number {
  if (cursor.paragraphIndex < 0) return 0;
  return Math.abs(paragraphIndex - cursor.paragraphIndex);
}

function getWordClasses(word: WordType, isInActiveChunk: boolean): string {
  const base = "word-span inline transition-all duration-300 ease-out";
  switch (word.status) {
    case "active":   return `${base} word-active`;
    case "correct":  return `${base} word-correct`;
    case "skipped":  return `${base} word-skipped`;
    case "wrong":    return `${base} word-wrong`;
    default:         return `${base} ${isInActiveChunk ? "word-pending-visible" : "word-pending"}`;
  }
}

function getParagraphStyles(distance: number): React.CSSProperties {
  const base = { transition: "filter 0.4s ease, opacity 0.4s ease" };
  if (distance === 0) return { ...base, filter: "blur(0px)", opacity: 1 };
  if (distance === 1) return { ...base, filter: "blur(4px)", opacity: 0.35 };
  return { ...base, filter: "blur(8px)", opacity: 0.15 };
}

function getChunkStyles(isActive: boolean): React.CSSProperties {
  return {
    display: "inline",
    padding: "0.18rem 0.28rem",
    borderRadius: "0.5rem",
    background: isActive ? "linear-gradient(135deg, rgba(59,130,246,0.22), rgba(99,102,241,0.16))" : "transparent",
    boxShadow: isActive ? "0 0 0 1px rgba(96,165,250,0.28), 0 10px 24px rgba(37,99,235,0.14)" : "none",
    transition: "background 220ms ease, box-shadow 220ms ease, transform 220ms ease",
  };
}

// ── MEMOIZED SUB-COMPONENTS ─────────────────────────────────────────────────

/**
 * ReadingWord - Only re-renders if the word state actually changes.
 */
const ReadingWord = memo(({ word, isActive, isLast }: { word: WordType; isActive: boolean; isLast: boolean }) => (
  <span className={getWordClasses(word, isActive)} id={`w-${word.id}`}>
    {word.display}{!isLast && " "}
  </span>
), (prev, next) => (
  prev.word.status === next.word.status && 
  prev.isActive === next.isActive &&
  prev.word.display === next.word.display
));

ReadingWord.displayName = "ReadingWord";

/**
 * ReadingChunk - Group of words.
 */
const ReadingChunk = memo(({ chunk, isActive, pIdx, sIdx, cIdx }: { 
  chunk: Chunk; isActive: boolean; pIdx: number; sIdx: number; cIdx: number 
}) => (
  <span
    className={`chunk-span inline ${isActive ? "chunk-active" : ""} ${chunk.status === "complete" ? "chunk-complete" : ""}`}
    id={`chunk-${pIdx}-${sIdx}-${cIdx}`}
    style={getChunkStyles(isActive)}
  >
    {chunk.words.map((word, wIdx) => (
      <ReadingWord 
        key={word.id} 
        word={word} 
        isActive={isActive} 
        isLast={wIdx === chunk.words.length - 1} 
      />
    ))}
  </span>
), (prev, next) => (
  prev.isActive === next.isActive && 
  prev.chunk.status === next.chunk.status &&
  prev.chunk.words === next.chunk.words // Shallow check is fine because we replace word objects on status change
));

ReadingChunk.displayName = "ReadingChunk";

/**
 * ReadingParagraph - High-level block. Only re-renders if distance changes.
 */
const ReadingParagraph = memo(({ paragraph, pIdx, cursor }: { 
  paragraph: any; pIdx: number; cursor: ReadingCursor 
}) => {
  const distance = getParagraphDistance(pIdx, cursor);
  const style = getParagraphStyles(distance);

  // If the paragraph is buried far away, we don't even need to calculate sub-renders
  if (distance > 2) {
    return <div style={style} className="paragraph-block mb-8" />;
  }

  return (
    <div className="paragraph-block mb-8 leading-relaxed" id={`paragraph-${pIdx}`} style={style}>
      {paragraph.sentences.map((sentence: Sentence, sIdx: number) => (
        <span key={sentence.id} className="sentence-span">
          {sentence.chunks.map((chunk, cIdx) => (
            <React.Fragment key={chunk.id}>
              <ReadingChunk 
                chunk={chunk}
                pIdx={pIdx} sIdx={sIdx} cIdx={cIdx}
                isActive={pIdx === cursor.paragraphIndex && sIdx === cursor.sentenceIndex && cIdx === cursor.chunkIndex}
              />
              {cIdx < sentence.chunks.length - 1 && " "}
            </React.Fragment>
          ))}
          {sIdx < paragraph.sentences.length - 1 && " "}
        </span>
      ))}
    </div>
  );
});

ReadingParagraph.displayName = "ReadingParagraph";

// ── MAIN COMPONENT ──────────────────────────────────────────────────────────

export default function BlurGate({ story, cursor }: BlurGateProps) {
  // Main container remains stable, only paragraphs react to cursor updates
  return (
    <div className="blur-gate-container" id="blur-gate">
      {story.paragraphs.map((paragraph, pIdx) => (
        <ReadingParagraph 
          key={paragraph.id} 
          paragraph={paragraph} 
          pIdx={pIdx} 
          cursor={cursor} 
        />
      ))}
    </div>
  );
}
