# Times of India headlines: profile (D30)

Source file: `data/external/india-news-headlines.csv`, 3,650,970 data rows. Columns: ['publish_date', 'headline_category', 'headline_text'].

## 1. Date range and format

- Parse with `%Y%m%d`: 3,650,970 of 3,650,970 rows parse, **0 failures**. All values are 8 characters: True.
- First publish_date: **2001-01-02**; last: **2022-03-31**.
- Distinct dates: 7,717; calendar days in range: 7,759; days with no headline at all: 42.
- Empty headline_text rows: 0; exact duplicate (date, headline) rows: 162,098.

## 2. Headlines per year and share of `unknown` category

| year | headlines | headlines/day | YoY % | % unknown |
|---|---|---|---|---|
| 2001.0 | 57121.0 | 177.4 | nan | 16.8 |
| 2002.0 | 115349.0 | 316.0 | 102.0 | 16.6 |
| 2003.0 | 99679.0 | 273.1 | -14.0 | 14.7 |
| 2004.0 | 66453.0 | 181.6 | -33.0 | 7.2 |
| 2005.0 | 48777.0 | 133.6 | -27.0 | 11.3 |
| 2006.0 | 62521.0 | 171.3 | 28.0 | 14.7 |
| 2007.0 | 86740.0 | 237.6 | 39.0 | 15.9 |
| 2008.0 | 128098.0 | 350.0 | 48.0 | 12.2 |
| 2009.0 | 206075.0 | 564.6 | 61.0 | 8.9 |
| 2010.0 | 163399.0 | 447.7 | -21.0 | 13.6 |
| 2011.0 | 242831.0 | 665.3 | 49.0 | 10.7 |
| 2012.0 | 254043.0 | 694.1 | 5.0 | 5.3 |
| 2013.0 | 254008.0 | 695.9 | -0.0 | 3.5 |
| 2014.0 | 254565.0 | 697.4 | 0.0 | 3.9 |
| 2015.0 | 254883.0 | 698.3 | 0.0 | 7.2 |
| 2016.0 | 255910.0 | 699.2 | 0.0 | 0.0 |
| 2017.0 | 254330.0 | 696.8 | -1.0 | 0.0 |
| 2018.0 | 254532.0 | 697.3 | 0.0 | 0.0 |
| 2019.0 | 182144.0 | 499.0 | -28.0 | 0.0 |
| 2020.0 | 182609.0 | 498.9 | 0.0 | 0.0 |
| 2021.0 | 182003.0 | 498.6 | -0.0 | 0.0 |
| 2022.0 | 44900.0 | 498.9 | -75.0 | 0.0 |

Overall `unknown`: 5.7% of all headlines; distinct category values: 1,041.

## 3. Top 30 categories overall

| category | headlines | share_pct |
|---|---|---|
| india | 297491 | 8.15 |
| unknown | 209583 | 5.74 |
| city.mumbai | 150451 | 4.12 |
| city.delhi | 137648 | 3.77 |
| business.india-business | 121195 | 3.32 |
| city.hyderabad | 119024 | 3.26 |
| city.chandigarh | 117718 | 3.22 |
| city.bengaluru | 98635 | 2.7 |
| city.pune | 98633 | 2.7 |
| city.ahmedabad | 98269 | 2.69 |
| city.kolkata | 93978 | 2.57 |
| entertainment.hindi.bollywood | 93099 | 2.55 |
| city.lucknow | 91764 | 2.51 |
| city.goa | 88978 | 2.44 |
| city.nagpur | 87546 | 2.4 |
| city.patna | 80635 | 2.21 |
| city.chennai | 79253 | 2.17 |
| city.jaipur | 66238 | 1.81 |
| home.campaigns | 48646 | 1.33 |
| sports.icc-world-cup-2015 | 40762 | 1.12 |
| business.international-business | 36653 | 1.0 |
| city.gurgaon | 33573 | 0.92 |
| city.kochi | 33086 | 0.91 |
| citizen.stories | 30999 | 0.85 |
| city.bhubaneswar | 30088 | 0.82 |
| city.bhopal | 29295 | 0.8 |
| tv.news.hindi | 28766 | 0.79 |
| city.thiruvananthapuram | 28194 | 0.77 |
| city.ranchi | 27928 | 0.76 |
| city.ludhiana | 27600 | 0.76 |

Top-level category (text before the first dot), top 15:

| top_level | headlines |
|---|---|
| city | 2122043 |
| india | 297491 |
| entertainment | 232591 |
| unknown | 209583 |
| business | 160177 |
| sports | 131008 |
| home | 100215 |
| world | 66305 |
| life-style | 45214 |
| tv | 39296 |
| tech | 37130 |
| citizen | 30999 |
| news | 13987 |
| edit-page | 13699 |
| elections | 10177 |

## 4. Keyword-matching headlines

Keyword list (fixed before modelling). Case-insensitive whole words/phrases: ['repo rate', 'reverse repo', 'sensex', 'nifty', 'inflation', 'rupee', 'budget', 'crude oil', 'stock market', 'share market', 'interest rate', 'monetary policy', 'fiscal deficit', 'forex', 'disinvestment']. Case-sensitive acronyms: ['RBI', 'SEBI', 'GDP', 'FII', 'FIIs', 'Fed', 'IMF', 'GST'].

Total matches: **38,113** of 3,650,970 headlines (1.04%).

Matches per term (a headline can match several terms):

| term | headlines |
|---|---|
| budget | 10118 |
| sensex | 6957 |
| RBI | 5130 |
| rupee | 4558 |
| GST | 3994 |
| inflation | 2732 |
| Fed | 1368 |
| nifty | 1049 |
| GDP | 908 |
| forex | 561 |
| IMF | 511 |
| FIIs | 505 |
| SEBI | 300 |
| FII | 297 |
| disinvestment | 294 |
| interest rate | 281 |
| crude oil | 246 |
| stock market | 227 |
| fiscal deficit | 215 |
| reverse repo | 81 |
| monetary policy | 70 |
| repo rate | 69 |
| share market | 14 |

Per-year hits per trading-day window `(previous trading day, T]` (weekend/holiday headlines roll forward):

| year | trading_days | kw headlines | % of headlines | median/day | p10 | p90 | % days with 0 hits |
|---|---|---|---|---|---|---|---|
| 2001.0 | 247.0 | 421.0 | 0.74 | 1.0 | 0.0 | 5.0 | 41.7 |
| 2002.0 | 251.0 | 889.0 | 0.77 | 3.0 | 0.0 | 8.0 | 14.3 |
| 2003.0 | 254.0 | 780.0 | 0.78 | 2.0 | 0.0 | 6.700000000000017 | 16.1 |
| 2004.0 | 254.0 | 619.0 | 0.93 | 1.0 | 0.0 | 5.0 | 23.6 |
| 2005.0 | 251.0 | 340.0 | 0.7 | 1.0 | 0.0 | 3.0 | 40.6 |
| 2006.0 | 250.0 | 663.0 | 1.06 | 2.0 | 0.0 | 5.099999999999994 | 16.4 |
| 2007.0 | 249.0 | 970.0 | 1.12 | 3.0 | 1.0 | 7.0 | 5.6 |
| 2008.0 | 246.0 | 1548.0 | 1.21 | 5.0 | 2.0 | 11.0 | 0.4 |
| 2009.0 | 243.0 | 2210.0 | 1.07 | 8.0 | 5.0 | 13.0 | 0.0 |
| 2010.0 | 252.0 | 2352.0 | 1.44 | 8.0 | 5.0 | 14.900000000000006 | 0.0 |
| 2011.0 | 247.0 | 2966.0 | 1.22 | 10.0 | 6.0 | 20.0 | 0.0 |
| 2012.0 | 251.0 | 2453.0 | 0.97 | 7.0 | 4.0 | 16.0 | 0.4 |
| 2013.0 | 250.0 | 2950.0 | 1.16 | 8.0 | 4.0 | 18.099999999999994 | 0.0 |
| 2014.0 | 244.0 | 2100.0 | 0.82 | 6.0 | 3.0 | 14.0 | 0.0 |
| 2015.0 | 248.0 | 2361.0 | 0.93 | 7.0 | 3.700000000000003 | 15.0 | 0.0 |
| 2016.0 | 247.0 | 2302.0 | 0.9 | 7.0 | 4.0 | 17.0 | 0.0 |
| 2017.0 | 248.0 | 5053.0 | 1.99 | 15.5 | 7.0 | 40.30000000000001 | 0.0 |
| 2018.0 | 246.0 | 2555.0 | 1.0 | 8.0 | 4.0 | 19.0 | 0.0 |
| 2019.0 | 245.0 | 1488.0 | 0.82 | 5.0 | 2.0 | 11.0 | 2.0 |
| 2020.0 | 252.0 | 1094.0 | 0.6 | 3.0 | 1.0 | 8.0 | 5.2 |
| 2021.0 | 248.0 | 1330.0 | 0.73 | 4.0 | 1.0 | 11.0 | 3.6 |
| 2022.0 | 61.0 | 669.0 | 1.49 | 9.0 | 4.0 | 22.0 | 0.0 |

## 5. Coverage problems and volume drift

Years where total headline volume changed by more than 40% versus the previous year:

| year | headlines | yoy_change_pct |
|---|---|---|
| 2002.0 | 115349.0 | 102.0 |
| 2008.0 | 128098.0 | 48.0 |
| 2009.0 | 206075.0 | 61.0 |
| 2011.0 | 242831.0 | 49.0 |
| 2022.0 | 44900.0 | -75.0 |

Months whose volume is more than 1.8x or less than 0.5x the trailing 12-month median: 8: 2001-07 (4.60x), 2001-08 (10.30x), 2001-09 (11.05x), 2001-10 (6.48x), 2001-11 (5.15x), 2001-12 (5.01x), 2002-01 (3.92x), 2002-02 (1.86x)

Correlation across years between total headlines/day and keyword hits/day (median): 0.79. Keyword share of headlines ranges from 0.60% to 1.99%.
Trading days with at least one headline in the window but zero keyword hits (all years): 7.6%; trading days with no headline at all in the window: 0.44%.

## 6. Ten random keyword-matched headlines, one per sampled year (seed 42)

| date | category | matched | headline |
|---|---|---|---|
| 2002-02-16 | city.pune | budget | Experts expect fare hike in rail budget |
| 2003-12-05 | unknown | IMF | Africa should emulate India: IMF |
| 2005-02-28 | business.india-business | budget | India Inc welcomes PC's budget |
| 2008-02-08 | india | budget | Rail budget to be 'people friendly': Lalu |
| 2010-11-11 | city.pune | budget | Poor response for budget suggestions |
| 2011-01-12 | unknown | Sensex | Sensex up by 338 points |
| 2014-07-11 | edit-page | budget | An incremental budget: Jaitley provides some incentives for growth but falls short of creating a transformative environment |
| 2016-06-06 | business.india-business | Nifty, Sensex | Sensex opens flat; Nifty below 8250; Cipla gains |
| 2017-07-27 | business.international-business | Fed | Fed holds rates steady; sees balance sheet normalization starting 'relatively soon' |
| 2019-12-17 | business.india-business | RBI | As NEFT goes 24/7; RBI bars banks from charging fees |

Extra spot-check of the noisiest-looking terms (3 random headlines each):

- `budget` (10,118 matches):
  - 2022-03-26 [city.vijayawada] Budget reflects poll manifesto; fulfils public aspirations: Jagan
  - 2017-12-27 [city.ranchi] Budget session from January 17
  - 2017-10-04 [business.international-business] Trump praises response to Puerto Rico; says crisis straining budget
- `Fed` (1,368 matches):
  - 2016-04-16 [sports.tennis] US power to 2-0 Fed Cup lead over Australia
  - 2017-09-21 [business.international-business] INSTANT VIEW-Fed keeps rates steady; approves portfolio cuts in October
  - 2017-03-17 [business.international-business] Fed eases bank merger rules by lifting size threshold for review
- `GST` (3,994 matches):
  - 2017-09-05 [city.chennai] NEET: Students form human chain on GST Rd
  - 2017-06-15 [business.india-business] Telangana ready to roll-out GST from July one: Official
  - 2017-07-10 [city.bengaluru] GST regime increases opportunities for BCom students

## 7. Follow-up diagnostics

Daily headline counts per publish date, by year (a near-constant count of ~700 in 2012-2018 and ~500 in 2019-2022 looks like a per-day sampling cap in how the dataset was built, not like real newsroom volume):

| year | mean | std | min | max | cv |
|---|---|---|---|---|---|
| 2001.0 | 177.4 | 146.6 | 1.0 | 585.0 | 0.826 |
| 2002.0 | 316.0 | 74.3 | 66.0 | 597.0 | 0.235 |
| 2003.0 | 273.1 | 51.9 | 151.0 | 425.0 | 0.19 |
| 2004.0 | 181.6 | 54.2 | 32.0 | 366.0 | 0.298 |
| 2005.0 | 133.6 | 38.4 | 48.0 | 236.0 | 0.288 |
| 2006.0 | 171.3 | 30.1 | 57.0 | 266.0 | 0.176 |
| 2007.0 | 237.6 | 61.9 | 89.0 | 510.0 | 0.26 |
| 2008.0 | 350.0 | 77.5 | 149.0 | 579.0 | 0.221 |
| 2009.0 | 564.6 | 91.6 | 247.0 | 700.0 | 0.162 |
| 2010.0 | 447.7 | 104.4 | 190.0 | 694.0 | 0.233 |
| 2011.0 | 665.3 | 59.9 | 314.0 | 700.0 | 0.09 |
| 2012.0 | 694.1 | 22.8 | 427.0 | 700.0 | 0.033 |
| 2013.0 | 695.9 | 16.4 | 448.0 | 700.0 | 0.024 |
| 2014.0 | 697.4 | 7.8 | 589.0 | 706.0 | 0.011 |
| 2015.0 | 698.3 | 2.8 | 663.0 | 700.0 | 0.004 |
| 2016.0 | 699.2 | 10.6 | 498.0 | 700.0 | 0.015 |
| 2017.0 | 696.8 | 33.9 | 84.0 | 700.0 | 0.049 |
| 2018.0 | 697.3 | 15.6 | 498.0 | 701.0 | 0.022 |
| 2019.0 | 499.0 | 1.1 | 495.0 | 500.0 | 0.002 |
| 2020.0 | 498.9 | 1.3 | 492.0 | 500.0 | 0.003 |
| 2021.0 | 498.6 | 1.5 | 487.0 | 500.0 | 0.003 |
| 2022.0 | 498.9 | 1.6 | 491.0 | 500.0 | 0.003 |

Top-level categories, headline counts 2017-2020 (largest 2018->2019 changes):

| top | 2017 | 2018 | 2019 | 2020 | chg_2018_to_2019 |
|---|---|---|---|---|---|
| city | 159198 | 167044 | 124214 | 159548 | -42830 |
| entertainment | 17956 | 21236 | 11661 | 5309 | -9575 |
| sports | 12485 | 8898 | 3079 | 607 | -5819 |
| business | 37886 | 8936 | 5120 | 3898 | -3816 |
| world | 4030 | 4737 | 1250 | 951 | -3487 |
| citizen | 96 | 15965 | 12514 | 1508 | -3451 |

(and the largest increases)

| top | 2017 | 2018 | 2019 | 2020 | chg_2018_to_2019 |
|---|---|---|---|---|---|
| gadgets-news | 0 | 100 | 949 | 125 | 849 |
| politics | 0 | 124 | 1195 | 269 | 1071 |
| elections | 2514 | 1446 | 4480 | 670 | 3034 |

Keyword headlines per year under four definitions (A = D30 list as profiled; B = drop GST, Fed Cup, and 'budget' unless it is Union/Rail/Economic Survey/finance-context; C = only top-level category `business`; D = business, india, edit-page or unknown):

| year | A_full_list | B_no_GST_FedCup_loose_budget | C_full_list_in_business_only | D_full_list_business_india_editpage_unknown | all_headlines | business_headlines | A_per_1000 | C_per_1000_business |
|---|---|---|---|---|---|---|---|---|
| 2001.0 | 421.0 | 359.0 | 286.0 | 352.0 | 57121.0 | 3342.0 | 7.4 | 85.6 |
| 2002.0 | 889.0 | 598.0 | 485.0 | 592.0 | 115349.0 | 5994.0 | 7.7 | 80.9 |
| 2003.0 | 780.0 | 531.0 | 418.0 | 533.0 | 99679.0 | 5206.0 | 7.8 | 80.3 |
| 2004.0 | 619.0 | 418.0 | 331.0 | 458.0 | 66453.0 | 4384.0 | 9.3 | 75.5 |
| 2005.0 | 340.0 | 219.0 | 186.0 | 258.0 | 48777.0 | 2791.0 | 7.0 | 66.6 |
| 2006.0 | 663.0 | 550.0 | 457.0 | 581.0 | 62521.0 | 4032.0 | 10.6 | 113.3 |
| 2007.0 | 970.0 | 846.0 | 716.0 | 885.0 | 86740.0 | 6660.0 | 11.2 | 107.5 |
| 2008.0 | 1548.0 | 1330.0 | 1016.0 | 1346.0 | 128098.0 | 7298.0 | 12.1 | 139.2 |
| 2009.0 | 2210.0 | 1702.0 | 1200.0 | 1729.0 | 206075.0 | 7435.0 | 10.7 | 161.4 |
| 2010.0 | 2352.0 | 2014.0 | 1221.0 | 2054.0 | 163399.0 | 6458.0 | 14.4 | 189.1 |
| 2011.0 | 2966.0 | 2398.0 | 1381.0 | 2252.0 | 242831.0 | 7419.0 | 12.2 | 186.1 |
| 2012.0 | 2453.0 | 1761.0 | 1270.0 | 1582.0 | 254043.0 | 8575.0 | 9.7 | 148.1 |
| 2013.0 | 2950.0 | 2267.0 | 1506.0 | 1762.0 | 254008.0 | 9059.0 | 11.6 | 166.2 |
| 2014.0 | 2100.0 | 1432.0 | 1099.0 | 1326.0 | 254565.0 | 7146.0 | 8.2 | 153.8 |
| 2015.0 | 2361.0 | 1402.0 | 1084.0 | 1468.0 | 254883.0 | 6841.0 | 9.3 | 158.5 |
| 2016.0 | 2302.0 | 1405.0 | 1139.0 | 1306.0 | 255910.0 | 7028.0 | 9.0 | 162.1 |
| 2017.0 | 5053.0 | 1846.0 | 3153.0 | 3310.0 | 254330.0 | 37886.0 | 19.9 | 83.2 |
| 2018.0 | 2555.0 | 1416.0 | 1449.0 | 1530.0 | 254532.0 | 8936.0 | 10.0 | 162.2 |
| 2019.0 | 1488.0 | 767.0 | 749.0 | 803.0 | 182144.0 | 5120.0 | 8.2 | 146.3 |
| 2020.0 | 1094.0 | 484.0 | 389.0 | 408.0 | 182609.0 | 3898.0 | 6.0 | 99.8 |
| 2021.0 | 1330.0 | 539.0 | 455.0 | 479.0 | 182003.0 | 3764.0 | 7.3 | 120.9 |
| 2022.0 | 669.0 | 235.0 | 157.0 | 170.0 | 44900.0 | 905.0 | 14.9 | 173.5 |
