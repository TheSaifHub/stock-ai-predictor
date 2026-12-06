"use client";
import { useEffect, useRef } from "react";
import { ColorType, createChart, LineSeries } from "lightweight-charts";
import type { Point } from "./api-data";

const indexPoints = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

export function PriceChart({ series }: { series: Point[] }) {
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!host.current) return;
    const chart = createChart(host.current, {
      autoSize: true,
      localization: { priceFormatter: indexPoints.format },
      layout: { fontSize: 14, background: { type: ColorType.Solid, color: "#101a24" }, textColor: "#a3b4c4" },
      grid: { vertLines: { visible: false }, horzLines: { color: "#24323e" } },
      rightPriceScale: { borderVisible: false }, timeScale: { borderVisible: false },
    });
    const line = chart.addSeries(LineSeries, { color: "#75e4bb", lineWidth: 2, priceLineVisible: false });
    line.setData(series.map(({ date, close }) => ({ time: date, value: close })));
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [series]);
  return <div ref={host} className="chart" role="img" aria-label={`Daily SENSEX closes from ${series[0].date} through ${series.at(-1)?.date}`} />;
}
