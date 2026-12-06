export interface Read {
  data_as_of: string;
  stale: boolean;
  probability_up: number;
  training_base_rate: number;
  top_factors: string[];
  dev_auc: number;
  dev_accuracy: number;
  holdout_auc: number;
  holdout_auc_ci_95: [number, number];
}
export type Point = { date: string; close: number };
export type Returns = { signal: number; buy_and_hold: number; matched_exposure: number };
export interface History {
  data_as_of: string;
  stale: boolean;
  series: Point[];
  summary: { cagr_at_5bps_per_side: { development: Returns; holdout: Returns } };
}
export async function fetchApi<T>(route: string): Promise<T> {
  const base = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
  const response = await fetch(new URL(route, base), { cache: "no-store", signal: AbortSignal.timeout(45000) });
  if (!response.ok) throw new Error("API unavailable");
  return response.json();
}
