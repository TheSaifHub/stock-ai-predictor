import { fetchApi } from "./api-data";

type Metrics = {
  auc: number | null;
  auc_ci_95: [number, number] | null;
  brier_skill: number;
  accuracy: number;
  baseline_accuracy: number;
};
type Ledger = { days_tracked: number; resolved: number; voided: number; provisional: number; confirmed: number; metrics: Metrics | null; headline: Metrics | null };

function Scores({ values }: { values: Metrics }) {
  const percent = (n: number) => (100 * n).toFixed(1) + "%";
  return <p>AUC {values.auc?.toFixed(3) ?? "unavailable"} (95% block-bootstrap CI {values.auc_ci_95?.map(n => n.toFixed(3)).join("–") ?? "unavailable"}).
    {" "}Brier skill {values.brier_skill.toFixed(3)}. Accuracy {percent(values.accuracy)} versus {percent(values.baseline_accuracy)} for the base rate.</p>;
}

export async function LiveTrackRecord() {
  let data: Ledger;
  try {
    data = await fetchApi<Ledger>("/api/ledger");
  } catch {
    return <section className="panel"><h2>Live track record</h2><p>Ledger unavailable.</p></section>;
  }
  return <section className="panel"><h2>Live track record</h2>
    <p>{data.days_tracked} predictions tracked · {data.provisional} provisional · {data.confirmed} confirmed · {data.resolved} resolved · {data.voided} void</p>
    <p>Metrics include resolved provisional and BSE-confirmed predictions. Voided predictions are excluded.</p>
    {data.headline && <><h3>Headline · First 250 resolved sessions</h3><Scores values={data.headline}/></>}
    {data.metrics ? <>{data.resolved !== 250 && <><h3>All resolved sessions</h3><Scores values={data.metrics}/></>}</>
      : <p>Collecting data, {data.resolved}/60 days.</p>}
  </section>;
}
