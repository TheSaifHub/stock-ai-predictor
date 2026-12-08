export default function ModelCard() {
  return <><h1>Model card</h1>
    <section className="panel"><h2>Next-session direction</h2>
      <p>After the SENSEX closes, a logistic regression estimates the probability that the next trading session closes above the latest close.</p>
      <h3>Inputs and training</h3><p>The model uses the latest daily percentage return and annualized volatility over 20 daily returns. The frozen model and scaler were fitted on 6,321 observations from March 30, 2000 through August 28, 2025. One boundary row was purged to keep its next-day label outside training.</p></section>
    <section className="panel"><h2>Evaluation</h2>
      <p>Across 20 expanding-window development folds, pooled AUC was 0.539 and accuracy was 53.27%. The final holdout covered 248 signal dates from September 1, 2025 through August 31, 2026.</p>
      <p>Holdout AUC was 0.511 (95% interval 0.43–0.59). Accuracy was 47.98% against a 50.00% majority baseline. Brier skill of −0.00354 means the constant training up-rate gave slightly better probability estimates.</p></section>
    <section className="panel"><h2>Limitations</h2><ul>
      <li>The target covers the SENSEX index as a whole. Individual companies can move differently.</li>
      <li>The target includes the overnight gap. A signal calculated after the close can first trade at the next open, after that gap has occurred.</li>
      <li>The holdout ended before the December 7, 2026 closing-auction revisions. Under those rules, the continuous-session VWAP and official closing index can differ. Using VWAP changes both daily returns and volatility. <a href="https://www.sebi.gov.in/legal/circulars/oct-2026/review-of-certain-aspects-of-the-closing-auction-session-market-timings-and-settlement-methodology-for-derivatives-contracts_105293.html">Closing-auction details</a></li>
      <li>The wide holdout interval includes chance-level ranking (AUC 0.50).</li>
      <li>Historical headline sentiment failed its development comparison and was excluded from the frozen model.</li>
    </ul></section></>;
}
