import {fetchApi} from "./api-data";

type Market = {level:number; change:number|null; as_of_ist:string; updated_at:string; sources:string[]; agreement:boolean; stale:boolean};
type Headline = {title:string; published:string; source:string; url:string; sentiment:number};
type News = {available:boolean; updated_at:string; items:Headline[]};

const ist = (stamp:string) => new Intl.DateTimeFormat("en-IN",{
  dateStyle:"medium",timeStyle:"short",timeZone:"Asia/Kolkata"
}).format(new Date(stamp))+" IST";

export async function LiveMarket() {
  const data = await fetchApi<Market>("/api/live").catch(()=>null);
  return <section className="panel"><h2>Live market</h2>{data ? <>
    <strong>{data.level.toLocaleString("en-IN",{minimumFractionDigits:2})}</strong>
    {data.change!==null && <span> ({data.change>=0?"+":""}{data.change.toFixed(2)} points)</span>}
    <p>Session close · {data.as_of_ist} IST <b className="badge">{data.stale?"Stale":data.agreement?"Corroborated":"Historical"}</b></p>
    <p>{data.agreement?"Verified by":"Source"}: {data.sources.join(" + ")}</p>
    <small>Last checked {ist(data.updated_at)}</small>
  </> : <p>Verified close unavailable.</p>}</section>;
}

export async function Headlines() {
  const news=await fetchApi<News>("/api/news").catch(()=>null);
  return <section className="panel"><h2>Today’s headlines</h2>
    <p>News shown for context. Historical tests found no predictive value; it is being tracked live.</p>
    {news?.available ? <ul>{news.items.slice(0,8).map(h=><li key={h.url}>
      <a href={h.url}>{h.title}</a> <span className="badge">{h.sentiment>0?"Positive":h.sentiment<0?"Negative":"Neutral"}</span>
      <small> {h.source} · {ist(h.published)}</small>
    </li>)}</ul> : <p>News unavailable.</p>}
    {news && <small>Last updated {ist(news.updated_at)}</small>}
  </section>;
}
