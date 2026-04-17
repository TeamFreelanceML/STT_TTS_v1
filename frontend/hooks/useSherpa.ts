"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import type { Story, Word, ReadingCursor } from "@/lib/types";
import { normalizeWord, getWordAtCursor, advanceCursor } from "@/lib/parseStory";

// ---------------------------------------------------------------------------
// Types for Sherpa-ONNX WASM
// ---------------------------------------------------------------------------

interface SherpaModule {
  onRuntimeInitialized?: () => void;
  locateFile?: (path: string, scriptDirectory: string) => string;
  setStatus?: (text: string) => void;
  [key: string]: any;
}

interface SherpaOnlineRecognizer {
  createStream: () => SherpaOnlineStream;
  isReady: (stream: SherpaOnlineStream) => boolean;
  decode: (stream: SherpaOnlineStream) => void;
  getResult: (stream: SherpaOnlineStream) => { text: string };
  delete?: () => void;
  free?: () => void;
}

interface SherpaOnlineStream {
  acceptWaveform: (sampleRate: number, samples: Float32Array) => void;
  inputFinished: () => void;
  delete?: () => void;
  free?: () => void;
}

// Global declaration for window object properties
declare global {
  interface Window {
    Module: SherpaModule;
    createOnlineRecognizer: (module: any, config: any) => SherpaOnlineRecognizer;
    [key: string]: any;
    crossOriginIsolated: boolean;
  }
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const SAMPLE_RATE = 16000;
const WASM_BASE_PATH = "/sherpa-onnx";
const BUFFER_SIZE = 16000 * 2; // 2 seconds of audio buffer

function formatInitError(err: unknown): string {
  if (err instanceof Error) return `${err.name}: ${err.message}`;
  if (typeof err === "string") return err;
  try {
    return JSON.stringify(err);
  } catch {
    return String(err);
  }
}

/**
 * Optimized Levenshtein: Uses two-row approach to avoid O(M*N) matrix allocation.
 */
function levenshteinDistance(a: string, b: string): number {
  if (a === b) return 0;
  if (a.length === 0) return b.length;
  if (b.length === 0) return a.length;

  let v0 = new Uint32Array(b.length + 1);
  let v1 = new Uint32Array(b.length + 1);

  for (let i = 0; i < v0.length; i++) v0[i] = i;

  for (let i = 0; i < a.length; i++) {
    v1[0] = i + 1;
    for (let j = 0; j < b.length; j++) {
      const cost = a[i] === b[j] ? 0 : 1;
      v1[j + 1] = Math.min(v1[j] + 1, v0[j + 1] + 1, v0[j] + cost);
    }
    for (let j = 0; j < v0.length; j++) v0[j] = v1[j];
  }

  return v0[b.length];
}

// ---------------------------------------------------------------------------
// Hook: useSherpa
// ---------------------------------------------------------------------------

export type SherpaStatus = "idle" | "loading" | "ready" | "listening" | "error";

export interface SherpaHookResult {
  status: SherpaStatus;
  statusMessage: string;
  start: (existingStream?: MediaStream) => Promise<void>; 
  stop: () => void;
  recognizedText: string;
  cursor: ReadingCursor;
  correctCount: number;
  advanceManual: (status: "correct" | "skipped") => void;
}

export function useSherpa(story: Story | null): SherpaHookResult {
  const [status, setStatus] = useState<SherpaStatus>("idle");
  const [statusMessage, setStatusMessage] = useState("Idle");
  const [recognizedText, setRecognizedText] = useState("");
  const [cursor, setCursor] = useState<ReadingCursor>({
    paragraphIndex: 0,
    sentenceIndex: 0,
    chunkIndex: 0,
    wordIndex: 0,
  });
  const [correctCount, setCorrectCount] = useState(0);
  const [hasInitialized, setHasInitialized] = useState(false);

  // Mutable Refs
  const recognizerRef = useRef<SherpaOnlineRecognizer | null>(null);
  const streamRef = useRef<SherpaOnlineStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const workletNodeRef = useRef<AudioWorkletNode | null>(null);
  const rawMediaStreamRef = useRef<MediaStream | null>(null);
  
  // Shared Buffer Refs
  const sharedBufferRef = useRef<SharedArrayBuffer | null>(null);
  const sharedStateRef = useRef<Int32Array | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const readPtrRef = useRef(0);

  const cursorRef = useRef<ReadingCursor>(cursor);
  const storyRef = useRef<Story | null>(story);
  const correctCountRef = useRef<number>(0);
  const lastResultRef = useRef<string>("");
  const statusRef = useRef(status);

  // Sync refs with state
  useEffect(() => { cursorRef.current = cursor; }, [cursor]);
  useEffect(() => { storyRef.current = story; }, [story]);
  useEffect(() => { statusRef.current = status; }, [status]);

  // -------------------------------------------------------------------------
  // Load WASM Module
  // -------------------------------------------------------------------------

  const loadWasmModule = useCallback((): Promise<void> => {
    return new Promise((resolve, reject) => {
      if (typeof window === "undefined") {
        reject(new Error("Cannot load WASM in SSR context"));
        return;
      }

      if (document.querySelector('script[src*="sherpa-onnx.js"]')) {
        if (typeof window.createOnlineRecognizer === "function") {
           setStatus("ready");
        }
        resolve();
        return;
      }

      if (window.Module && typeof window.createOnlineRecognizer === "function") {
        setStatus("ready");
        resolve();
        return;
      }

      setStatus("loading");
      setStatusMessage("Loading Neural Engine...");

      const win = window as any;
      const origProcess = win.process;
      const origRequire = win.require;
      win.process = undefined;
      win.require = undefined;

      const moduleConfig: SherpaModule = {
        locateFile: (path: string) => {
          if (path.endsWith(".wasm") || path.endsWith(".data")) {
            return `${WASM_BASE_PATH}/${path}`;
          }
          return path;
        },
        setStatus: (text: string) => {
          if (!text) setStatusMessage("Neural Engine active");
          else setStatusMessage(text);
        },
        onRuntimeInitialized: () => {
          console.log("[useSherpa] WASM Runtime Initialized");
          win.process = origProcess;
          win.require = origRequire;

          (async () => {
            try {
              const config = {
                featConfig: { sampleRate: SAMPLE_RATE, featureDim: 80 },
                modelConfig: {
                  transducer: {
                    encoder: `${window.location.origin}${WASM_BASE_PATH}/encoder.onnx`,
                    decoder: `${window.location.origin}${WASM_BASE_PATH}/decoder.onnx`,
                    joiner: `${window.location.origin}${WASM_BASE_PATH}/joiner.onnx`,
                  },
                  tokens: `${window.location.origin}${WASM_BASE_PATH}/tokens.txt`,
                  modelType: "zipformer",
                  numThreads: navigator.hardwareConcurrency || 4,
                },
              };

              const recognizer = window.createOnlineRecognizer(window.Module, config);
              if (!recognizer) throw new Error("createOnlineRecognizer returned null");
              recognizerRef.current = recognizer;
              setStatus("ready");
              setStatusMessage("Ready — Click Start to begin reading");
              resolve();
            } catch (err) {
              console.error("[useSherpa] Initialization Failure:", err);
              setStatus("error");
              setStatusMessage(`ASR Initializer Failed: ${formatInitError(err)}`);
              reject(err);
            }
          })().catch(reject);
        }
      };

      window.Module = moduleConfig;
      const apiScript = document.createElement("script");
      apiScript.src = `${WASM_BASE_PATH}/sherpa-onnx.js`;
      apiScript.async = true;
      apiScript.onload = () => {
        const glueScript = document.createElement("script");
        glueScript.src = `${WASM_BASE_PATH}/sherpa-onnx-wasm-main-asr.js`;
        glueScript.async = true;
        document.head.appendChild(glueScript);
      };
      document.head.appendChild(apiScript);
    });
  }, []);

  useEffect(() => {
    if (!hasInitialized && typeof window !== "undefined") {
      setHasInitialized(true);
      loadWasmModule().catch(() => {});
    }
  }, [hasInitialized, loadWasmModule]);

  // -------------------------------------------------------------------------
  // Match results
  // -------------------------------------------------------------------------

  const processResult = useCallback((text: string) => {
    const curStory = storyRef.current;
    if (!curStory || !text.trim()) return;

    // TAIL PARSING
    const rawTokens = text.trim().split(/\s+/);
    const slices = rawTokens.slice(-3); // Look at last 3 tokens for better robustness
    const tokens = slices.map(t => normalizeWord(t)).filter(t => t.length > 0);
    if (tokens.length === 0) return;

    const lastToken = tokens[tokens.length - 1];
    const curCursor = cursorRef.current;

    let matchedPos: { cursor: ReadingCursor; word: Word } | null = null;
    const currentTarget = getWordAtCursor(curStory, curCursor);
    
    // FAST-PATH: Exact match check
    if (currentTarget && lastToken === currentTarget.text) {
        matchedPos = { cursor: { ...curCursor }, word: currentTarget };
    } else {
        let scanCursor: ReadingCursor | null = { ...curCursor };
        for (let i = 0; i < 4; i++) {
            if (!scanCursor) break;
            const targetWord = getWordAtCursor(curStory, scanCursor);
            if (!targetWord) break;

            const isExact = lastToken === targetWord.text;
            const isFuzzy = targetWord.text.length > 2 && levenshteinDistance(lastToken, targetWord.text) <= 1;

            if (isExact || isFuzzy) {
              matchedPos = { cursor: { ...scanCursor }, word: targetWord };
              break;
            }
            scanCursor = advanceCursor(curStory, scanCursor);
        }
    }

    if (matchedPos) {
      matchedPos.word.status = "correct";
      correctCountRef.current++;
      setCorrectCount(correctCountRef.current);

      const next = advanceCursor(curStory, matchedPos.cursor);
      if (next) {
        const nextWord = getWordAtCursor(curStory, next);
        if (nextWord) nextWord.status = "active";
        setCursor(next);
        cursorRef.current = next;
      } else {
        setCursor({ paragraphIndex: -1, sentenceIndex: -1, chunkIndex: -1, wordIndex: -1 });
        setStatus("ready"); 
      }
    }
  }, []);

  const resetStoryProgress = useCallback(() => {
    const curStory = storyRef.current;
    if (!curStory) return;
    curStory.paragraphs.forEach(p => p.sentences.forEach(s => s.chunks.forEach(c => c.words.forEach(w => w.status = "pending"))));
    const startCursor = { paragraphIndex: 0, sentenceIndex: 0, chunkIndex: 0, wordIndex: 0 };
    const firstWord = getWordAtCursor(curStory, startCursor);
    if (firstWord) firstWord.status = "active";
    setCursor(startCursor);
    cursorRef.current = startCursor;
    correctCountRef.current = 0;
    setCorrectCount(0);
  }, []);

  const advanceManual = useCallback((newStatus: "correct" | "skipped") => {
    const curStory = storyRef.current;
    if (!curStory) return;
    const targetWord = getWordAtCursor(curStory, cursorRef.current);
    if (!targetWord) return;
    targetWord.status = newStatus;
    if (newStatus === "correct") {
      correctCountRef.current++;
      setCorrectCount(correctCountRef.current);
    }
    const next = advanceCursor(curStory, cursorRef.current);
    if (next) {
      const nextWord = getWordAtCursor(curStory, next);
      if (nextWord) nextWord.status = "active";
      setCursor(next);
      cursorRef.current = next;
    } else {
      setCursor({ paragraphIndex: -1, sentenceIndex: -1, chunkIndex: -1, wordIndex: -1 });
      setStatus("ready");
    }
  }, []);

  // -------------------------------------------------------------------------
  // Zero-Latency Highlighting Loop
  // -------------------------------------------------------------------------

  const pollSharedBuffer = useCallback(() => {
    if (!sharedStateRef.current || !sharedBufferRef.current || !streamRef.current || !recognizerRef.current) return;
    
    const writePtr = Atomics.load(sharedStateRef.current, 0);
    const bufferSize = sharedStateRef.current[2];
    const samplesView = new Float32Array(sharedBufferRef.current);
    
    if (writePtr > readPtrRef.current) {
        const numToRead = writePtr - readPtrRef.current;
        const samplesToProcess = new Float32Array(numToRead);
        
        for (let i = 0; i < numToRead; i++) {
            samplesToProcess[i] = samplesView[(readPtrRef.current + i) % bufferSize];
        }
        
        readPtrRef.current = writePtr;
        const stream = streamRef.current;
        
        stream.acceptWaveform(SAMPLE_RATE, samplesToProcess);
        while (recognizerRef.current.isReady(stream)) {
            recognizerRef.current.decode(stream);
        }

        const result = recognizerRef.current.getResult(stream);
        if (result?.text && result.text !== lastResultRef.current) {
            lastResultRef.current = result.text;
            setRecognizedText(result.text);
            processResult(result.text);
        }
    }
    pollTimerRef.current = requestAnimationFrame(pollSharedBuffer);
  }, [processResult]);

  // -------------------------------------------------------------------------
  // Recording controls
  // -------------------------------------------------------------------------

  const start = useCallback(async (existingStream?: MediaStream) => {
    if (!storyRef.current || !recognizerRef.current) return;
    resetStoryProgress();

    try {
      rawMediaStreamRef.current = existingStream || await navigator.mediaDevices.getUserMedia({ 
        audio: { channelCount: 1, sampleRate: SAMPLE_RATE, echoCancellation: true } 
      });

      const audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
      audioCtxRef.current = audioCtx;
      await audioCtx.audioWorklet.addModule(`${WASM_BASE_PATH}/sherpa-processor.js`);

      const source = audioCtx.createMediaStreamSource(rawMediaStreamRef.current);
      const isSharedSupported = typeof window !== 'undefined' && window.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined';
      
      let processorOptions = {};
      
      if (isSharedSupported) {
        const sab = new SharedArrayBuffer(BUFFER_SIZE * 4);
        const state = new Int32Array(new SharedArrayBuffer(12));
        state[2] = BUFFER_SIZE; // Buffer Size
        sharedBufferRef.current = sab;
        sharedStateRef.current = state;
        readPtrRef.current = 0;
        processorOptions = { sharedBuffer: sab, sharedState: state };
      }

      const workletNode = new AudioWorkletNode(audioCtx, "sherpa-processor", { processorOptions });
      source.connect(workletNode);
      workletNode.connect(audioCtx.destination);
      
      streamRef.current = recognizerRef.current.createStream();
      workletNodeRef.current = workletNode;
      setStatus("listening");
      setStatusMessage("Listening...");

      if (isSharedSupported) {
        pollTimerRef.current = requestAnimationFrame(pollSharedBuffer);
      } else {
        workletNode.port.onmessage = (event) => {
          if (statusRef.current !== "listening" || !streamRef.current || !recognizerRef.current) return;
          const { samples } = event.data;
          if (!samples) return;
          
          streamRef.current.acceptWaveform(SAMPLE_RATE, samples);
          while (recognizerRef.current.isReady(streamRef.current)) {
            recognizerRef.current.decode(streamRef.current);
          }
          const result = recognizerRef.current.getResult(streamRef.current);
          if (result?.text && result.text !== lastResultRef.current) {
            lastResultRef.current = result.text;
            setRecognizedText(result.text);
            processResult(result.text);
          }
        };
      }
    } catch (err) {
        setStatus("error");
        setStatusMessage(`Mic Fail: ${(err as Error).message}`);
    }
  }, [resetStoryProgress, processResult, pollSharedBuffer]);

  const stop = useCallback(() => {
    if (pollTimerRef.current) cancelAnimationFrame(pollTimerRef.current);
    if (workletNodeRef.current) {
      workletNodeRef.current.port.onmessage = null;
      workletNodeRef.current.disconnect();
    }
    if (audioCtxRef.current) audioCtxRef.current.close().catch(() => {});
    if (rawMediaStreamRef.current) rawMediaStreamRef.current.getTracks().forEach(t => t.stop());
    if (streamRef.current) {
      const s = streamRef.current;
      if (s.free) s.free(); else if (s.delete) (s as any).delete();
    }
    workletNodeRef.current = null;
    audioCtxRef.current = null;
    rawMediaStreamRef.current = null;
    sharedBufferRef.current = null;
    sharedStateRef.current = null;
    lastResultRef.current = "";
    setStatus("ready");
    setRecognizedText("");
  }, []);

  return { status, statusMessage, start, stop, recognizedText, cursor, correctCount, advanceManual };
}
