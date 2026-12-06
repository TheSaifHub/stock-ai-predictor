"use client";
import { motion, useReducedMotion } from "framer-motion";

export function Gauge({ probability, base }: { probability: number; base: number }) {
  const reduced = useReducedMotion();
  const arc = "M 24 116 A 96 96 0 0 1 216 116";
  return <div className="gauge">
    <svg viewBox="0 0 240 140" aria-hidden="true">
      <path d={arc} fill="none" stroke="#303b45" strokeWidth="14" />
      <motion.path d={arc} fill="none" stroke="var(--mint)" strokeWidth="14"
        initial={{ pathLength: reduced ? probability : 0 }} animate={{ pathLength: probability }}
        transition={{ duration: reduced ? 0 : 0.85 }} />
      <line x1="14" y1="116" x2="34" y2="116" stroke="#fff" strokeWidth="3" transform={`rotate(${base * 180} 120 116)`} />
      <text x="120" y="105" textAnchor="middle" className="gauge-number">{(probability * 100).toFixed(1)}%</text>
      <text x="24" y="136" textAnchor="middle">0%</text><text x="216" y="136" textAnchor="middle">100%</text>
    </svg>
    <small>│ Training base rate {(base * 100).toFixed(1)}%</small>
  </div>;
}
