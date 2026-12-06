export default function Loading() {
  return <div role="status" aria-busy="true"><h1>SENSEX Next-Day Read</h1><p>Loading market data…</p>
    <div className="overview motion-safe:animate-pulse" aria-hidden="true"><div className="panel skeleton"/><div className="panel skeleton"/></div>
  </div>;
}
