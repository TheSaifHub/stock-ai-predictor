import { fetchApi, type History, type Read, type Returns } from "./api-data";
import { Gauge } from "./gauge";
import { LiveTrackRecord } from "./live-track-record";
import { LiveMarket, Headlines } from "./live-market";
import { PriceChart } from "./price-chart";
import { MarketChat } from "./market-chat";

export const dynamic = "force-dynamic";
const strategies: [keyof Returns, string][] = [
  ["signal", "Model signal"], ["buy_and_hold", "Buy-and-hold"], ["matched_exposure", "Matched exposure"],
];
function AsOf({ date, stale }: { date: string; stale: boolean }) {
  return <span className="meta">As of <time dateTime={date}>{date}</time> {stale && <b className="badge">Stale data</b>}</span>;
}
function nextWeekday(asOf: string) {
  const day = new Date(asOf + "T00:00:00Z");
  do {
    day.setUTCDate(day.getUTCDate() + 1);
  } while (day.getUTCDay() === 0 || day.getUTCDay() === 6);
  return day.toISOString().slice(0, 10);
}
export default async function Home() {
  let read: Read;
  let history: History;
  try {
    [read, history] = await Promise.all([fetchApi<Read>("/api/read"), fetchApi<History>("/api/history")]);
  } catch {
    return <><h1>SENSEX Next-Day Read</h1><LiveMarket/><section className="panel" role="alert"><h2>Prediction unavailable</h2><p>The API needs 21 consecutive verified closes.</p><a href="/">Try again ↗</a></section><Headlines/><LiveTrackRecord/><MarketChat/></>;
  }
  const percent = (n: number) => (n * 100).toFixed(2) + "%";
  const results = history.summary.cagr_at_5bps_per_side;
  return <>
    <div className="heading"><h1>SENSEX Next-Day Read</h1><AsOf date={read.data_as_of} stale={read.stale}/></div>
    <div className="overview">
      <section className="panel forecast"><h2>Estimated chance of an up day: {(read.probability_up * 100).toFixed(1)}%</h2>
        <p className="meta">For the next session after {read.data_as_of}. Next trading day (weekday estimate): {nextWeekday(read.data_as_of)}.</p>
        <Gauge probability={read.probability_up} base={read.training_base_rate}/>
        <p className="meta text-center">Not investment advice</p></section>
      <section className="panel"><h2>Model track record</h2>
        <p className="track">Dev AUC <strong>{read.dev_auc.toFixed(3)}</strong> · holdout AUC <strong>{read.holdout_auc.toFixed(3)}</strong> (95% CI {read.holdout_auc_ci_95.map(n => n.toFixed(2)).join("–")}), statistically indistinguishable from chance on the holdout.</p>
        <p>Development accuracy {percent(read.dev_accuracy)}.</p>
        <h3>Top factors</h3><ul>{read.top_factors.map(f => <li key={f}>{f}</li>)}</ul>
      </section>
    </div>
    <section className="panel"><div className="sectionhead"><h2>SENSEX closing level</h2><AsOf date={history.data_as_of} stale={history.stale}/></div>
      <p>Five years · Daily close in index points</p><PriceChart series={history.series}/>
    </section>
    <LiveMarket/>
    <Headlines/>
    <LiveTrackRecord/>
    <MarketChat/>
    <h2 className="group-title">What we found</h2>
    <div className="overview findings"><article className="panel"><h3>Momentum</h3><p>Daily returns showed a statistically detectable momentum signal in development. Trading at the next open lost money after costs.</p></article>
    <article className="panel"><h3>News sentiment</h3><p>Adding headline sentiment produced no measurable improvement across eight walk-forward test blocks.</p></article></div>
    <section className="panel"><h2>Economic check</h2><p>Annualized returns after 5 basis points per side, with next-open execution.</p>
      <table><thead><tr><th>Strategy</th><th>Development</th><th>Holdout</th></tr></thead><tbody>
        {strategies.map(([key, label]) => <tr key={key}><th>{label}</th><td>{percent(results.development[key])}</td><td>{percent(results.holdout[key])}</td></tr>)}
      </tbody></table></section>
  </>;
}
