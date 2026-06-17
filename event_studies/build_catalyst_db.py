#!/usr/bin/env python3
"""
Build the TruEV exogenous-catalyst event database.

This is the data-gathering step for the event-study integration (see
../EVENT_STUDY_PLAN.md, Phase 3). Each row is a *dated, exogenous*
supply/demand catalyst — a real-world event that moved a TruEV component
metal for reasons outside the equity market (export bans, mine outages,
strikes, market halts, nationalizations, price prints).

Why exogenous catalysts: the existing model's "events" are just metal price
moves (endogenous), which is why metal->miner co-moves but barely forecasts.
Catalysts fire for outside reasons and can lead the equity reaction -> genuine
predictive content, and they sidestep the endogeneity critique.

Provenance: every event carries a source_url pulled from a web search on
2026-06-17. date_precision flags how exact the date is:
  exact   = the market-reaction / announcement day is well established
  approx  = correct to within a few days
  month   = only the month is reliable
  regime  = a gradual move, dated at its inflection (use with care)

SIGN CONVENTION (two columns, because they can diverge):
  metal_price_dir  : +1 bullish for the metal (supply cut / demand up),
                     -1 bearish (supply added / demand down), 0 ambiguous
  miner_equity_dir : expected sign for the EXPOSED miner basket. Diverges from
                     metal when the event hits the producer directly
                     (e.g. Chile lithium nationalization: metal ~0, SQM/ALB -1;
                      DRC cobalt ban: cobalt +1, but exporters can't ship -> 0).

Run:  python3 build_catalyst_db.py
Writes: catalyst_events.csv (master) + catalysts/<metal>_events.csv (per metal)
"""

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PER_METAL_DIR = os.path.join(HERE, "catalysts")
os.makedirs(PER_METAL_DIR, exist_ok=True)

# Exposed miner tickers per metal (mirror BASKET_MEMBERS in truev_model_v3.py)
EXPOSED = {
    "lithium":   "ALB,LAC,SGML,SQM,ALTM,LAAC,PLL",
    "copper":    "FCX,HBM,SCCO,TECK,BHP,RIO",
    "nickel":    "VALE,TMC,NILSY",
    "cobalt":    "GLNCY,VALE",
    "palladium": "ANGPY,IMPUY,PLG,SBSW",
    "platinum":  "ANGPY,IMPUY,PLG,SBSW",
}

# (event_date, precision, metal, event_type, metal_dir, miner_dir, title, description, source_url)
EVENTS = [
    # ── NICKEL ────────────────────────────────────────────────────────────
    ("2014-01-12", "approx", "nickel", "export_ban", +1, +1,
     "Indonesia first nickel ore export ban takes effect",
     "Indonesia outlaws export of unprocessed nickel ore (Mining Law 4/2009 buffer expires); tightens global ore supply.",
     "https://www.iea.org/policies/16084-prohibition-of-the-export-of-nickel-ore"),
    ("2017-01-12", "month", "nickel", "export_relax", -1, -1,
     "Indonesia relaxes nickel ore export ban",
     "Government Regulation 1/2017 allows limited low-grade (<1.7%) ore exports through Dec 2019; eases supply.",
     "https://www.nortonrosefulbright.com/en/knowledge/publications/b571b094/indonesia-amends-regulation-on-nickel-export-to-boost-production-of-value-added-products"),
    ("2017-02-02", "exact", "nickel", "mine_closure", +1, +1,
     "Philippines orders closure/suspension of ~28 mines (Gina Lopez audit)",
     "DENR orders 23 closures + 5 suspensions over environmental violations; affected nickel mines were ~half of Philippine ore output (world's top ore producer).",
     "https://denr.gov.ph/news-events/lopez-orders-closure-of-23-metallic-mines/"),
    ("2019-08-30", "approx", "nickel", "export_ban", +1, +1,
     "Indonesia announces reinstatement of full nickel ore export ban",
     "Indonesia brings forward total ore export ban to 1 Jan 2020; nickel price spikes on the news.",
     "https://www.iea.org/policies/16084-prohibition-of-the-export-of-nickel-ore"),
    ("2020-01-01", "exact", "nickel", "export_ban", +1, +1,
     "Indonesia full nickel ore export ban effective",
     "Total ban on unprocessed nickel ore exports comes into force.",
     "https://www.iea.org/policies/16084-prohibition-of-the-export-of-nickel-ore"),
    ("2022-03-08", "exact", "nickel", "market_halt", +1, +1,
     "LME nickel short squeeze and trading halt",
     "Nickel spikes ~250% to >$100k/t intraday on Tsingshan short squeeze; LME halts trading and cancels 8 Mar trades. Resumes 16 Mar.",
     "https://www.financialresearch.gov/working-papers/files/OFRwp-24-09_central-clearing-and-trade-cancellation.pdf"),
    ("2023-01-02", "regime", "nickel", "price_regime", -1, -1,
     "Nickel oversupply price crash begins (Indonesia glut)",
     "Nickel slides from ~$33k (Aug-22) to ~$15.8k/t (Nov-23) as Indonesian mined output explodes (0.36Mt 2017 -> 2.2Mt 2023). Regime marker.",
     "https://www.cruxinvestor.com/posts/indonesias-nickel-supply-the-global-price-slump-what-the-market-sell-off-signals-for-investors"),
    ("2024-07-11", "exact", "nickel", "mine_suspension", +1, +1,
     "BHP suspends Western Australia Nickel operations amid global glut",
     "BHP mothballs Nickel West (suspended Oct-24) after a sharp nickel-price slump; a supply-side response to the Indonesian glut.",
     "https://www.bhp.com/news/media-centre/releases/2024/07/western-australia-nickel-to-temporarily-suspend-operations"),

    # ── COBALT ────────────────────────────────────────────────────────────
    ("2018-04-15", "month", "cobalt", "price_peak", +1, 0,
     "Cobalt cycle peak (~$100k/t)",
     "Cobalt reaches an all-time high near $100k/t in Apr 2018 on supply-shortage fears / 'cobalt rush'; then crashes to ~$30k by 2019.",
     "https://www.proactiveinvestors.com/companies/news/900845/the-rise-fall-and-probable-rise-again-of-cobalt-900845.html"),
    ("2019-08-07", "approx", "cobalt", "mine_suspension", +1, 0,
     "Glencore announces Mutanda (world's largest cobalt mine) suspension",
     "Glencore to idle Mutanda from end-2019 on weak cobalt prices/costs; supply cut but signals soft market.",
     "https://www.spglobal.com/marketintelligence/en/news-insights/trending/lpyih4tqcwl62sokvt8dqw2"),
    ("2019-11-30", "month", "cobalt", "mine_suspension", +1, 0,
     "Mutanda cobalt/copper mine ceases production",
     "Mutanda halts a month early; removes a major share of global cobalt supply.",
     "https://www.mining.com/web/glencores-mutanda-mine-in-congo-shuts-a-month-early/"),
    ("2025-02-22", "exact", "cobalt", "export_ban", +1, 0,
     "DRC imposes temporary cobalt export ban (ARECOMS)",
     "DRC suspends all cobalt exports to address oversupply; cobalt prices later surge ~60%, hydroxide doubles. Exporters (CMOC/Glencore) blocked from shipping.",
     "https://www.mining-technology.com/news/cmoc-ixm-cobalt/"),
    ("2025-10-16", "exact", "cobalt", "export_relax", -1, 0,
     "DRC announces end of cobalt export ban, moves to quota system",
     "DRC to lift the eight-month export ban, replacing it with annual quotas.",
     "https://www.nasdaq.com/articles/drc-end-cobalt-export-ban-move-quota-system"),
    ("2025-12-23", "exact", "cobalt", "export_relax", -1, 0,
     "DRC resumes cobalt exports after ~10-month ban",
     "Exports restart under the quota regime, easing the acute supply squeeze.",
     "https://www.africanews.com/2025/12/23/democratic-republic-of-congo-resumes-cobalt-exports-after-10-month-ban/"),

    # ── LITHIUM ───────────────────────────────────────────────────────────
    ("2021-07-29", "exact", "lithium", "price_print", +1, +1,
     "Pilbara inaugural BMX spodumene auction ($1,250/dmt)",
     "First transparent spodumene auction clears at $1,250/dmt with 17 bidders; marks the start of the price-discovery-driven lithium bull run.",
     "https://www.hellenicshippingnews.com/pilbara-minerals-first-spodumene-platform-auction-concludes-at-1250-dmt-fob-port-hedland/"),
    ("2022-06-23", "exact", "lithium", "price_print", +1, +1,
     "Pilbara BMX spodumene auction prints record $6,350/dmt",
     "Pilbara Minerals' transparent spodumene auction sets a fresh record, reinforcing the lithium bull market.",
     "https://www.spglobal.com/commodity-insights/en/news-research/latest-news/metals/062322-australias-pilbara-sells-july-delivery-spot-spodumene-at-6350mt-above-market-expectations"),
    ("2022-08-16", "exact", "lithium", "demand_policy", 0, +1,
     "US Inflation Reduction Act signed (EV/battery critical-mineral incentives)",
     "IRA's domestic-sourcing EV credits boost demand for US/FTA-sourced lithium & battery metals; tailwind for Western producers (LAC, ALB US).",
     "https://www.supplychaindive.com/news/biden-signs-inflation-reduction-act-in-boost-to-us-electric-vehicle-product/629854/"),
    ("2022-11-15", "month", "lithium", "price_peak", +1, 0,
     "Lithium carbonate / spodumene cycle peak",
     "China battery-grade lithium carbonate peaks ~566k yuan/t (~$81k/t); Pilbara auction peaks ~$7,805/dmt. Top of the cycle.",
     "https://news.metal.com/newscontent/102612413/2023-lithium-carbonate-prices-fell-more-than-80-lithium-mining-companies-performance-collective-fall-battery-companies-still-have-expectations"),
    ("2022-12-31", "exact", "lithium", "demand_policy", -1, -1,
     "China fully ends NEV purchase subsidies",
     "After 13 years and a staged 10/20/30% taper, China's EV purchase subsidies are eliminated on 31 Dec 2022 — a demand headwind that helped trigger the 2023 lithium crash.",
     "https://technode.com/2022/12/09/chinese-ev-makers-rush-to-boost-year-end-sales-as-subsidies-expire/"),
    ("2023-01-02", "regime", "lithium", "price_regime", -1, -1,
     "Lithium price crash begins (2023, ~-80%)",
     "Battery-grade lithium carbonate falls from ~510k to ~97k yuan/t over 2023 (-81%) on China EV subsidy withdrawal and oversupply. Regime marker, not a single day.",
     "https://news.metal.com/newscontent/102612413/2023-lithium-carbonate-prices-fell-more-than-80-lithium-mining-companies-performance-collective-fall-battery-companies-still-have-expectations"),
    ("2023-04-20", "exact", "lithium", "nationalization", 0, -1,
     "Chile announces plan to nationalize lithium industry",
     "President Boric unveils national lithium strategy / state control in a televised address; hits Chilean producers SQM and ALB.",
     "https://www.cnbc.com/2023/04/21/chile-plans-to-nationalize-its-vast-lithium-industry.html"),
    ("2024-01-17", "exact", "lithium", "capex_cut", -1, -1,
     "Albemarle slashes capex and cuts jobs on lithium-price collapse",
     "World's largest lithium producer cuts 2024 capex to $1.6-1.8bn (from ~$2.1bn), defers a US refinery and reduces headcount amid falling prices.",
     "https://www.kitco.com/news/article/2024-01-17/albemarle-slashes-capex-reduces-headcount-due-lithium-sector-weakness"),
    ("2024-09-11", "exact", "lithium", "mine_suspension", +1, +1,
     "CATL suspends Jianxiawo lepidolite mine (Jiangxi)",
     "CATL halts its large Jiangxi lithium operation (~3% of global supply) as the mining permit lapses; lithium miners rally sharply on the supply cut.",
     "https://cnevpost.com/2024/09/11/catl-suspends-lithium-production-in-jiangxi/"),
    ("2025-11-21", "approx", "lithium", "mine_restart", -1, -1,
     "CATL aims to restart Jianxiawo lithium mine (~early Dec)",
     "CATL signals restart of its ~3%-of-global lithium mine, threatening to add supply back; a bearish catalyst after the 2024-25 squeeze.",
     "https://cnevpost.com/2025/11/21/catl-aims-restart-lithium-mine-dec/"),

    # ── COPPER ────────────────────────────────────────────────────────────
    ("2017-01-12", "exact", "copper", "export_ban", +1, +1,
     "Indonesia blocks Freeport Grasberg copper-concentrate exports",
     "Revised export rules halt Grasberg concentrate shipments from 12 Jan 2017 (~70Mlb/month of copper); ~12-week disruption at a top mine.",
     "https://www.indonesia-investments.com/news/news-columns/new-export-rules-operations-freeport-indonesia-in-jeopardy/item7615"),
    ("2017-02-09", "exact", "copper", "labor_strike", +1, +1,
     "Escondida (world's largest copper mine) 44-day strike begins",
     "BHP's Escondida workers strike from 9 Feb 2017; the longest strike in Chilean mining history, removing >120kt of copper.",
     "https://investingnews.com/bhp-strike-escondida-mine/"),
    ("2021-12-18", "approx", "copper", "labor_protest", +1, +1,
     "Las Bambas (Peru) blockade forces shutdown",
     "Community road blockade halts MMG's Las Bambas (~2% of global copper) into year-end.",
     "https://en.wikipedia.org/wiki/2021%E2%80%932022_Peruvian_mining_protests"),
    ("2022-02-20", "exact", "copper", "labor_protest", +1, +1,
     "MMG halts Las Bambas amid fresh blockade",
     "Renewed protests force MMG to stop Las Bambas production again.",
     "https://www.mining.com/mmg-to-halt-las-bambas-copper-mine-by-feb-20-amid-fresh-blockade/"),
    ("2022-04-20", "approx", "copper", "labor_protest", +1, +1,
     "Las Bambas suspended after community occupation (50+ day shutdown)",
     "Fuerabamba community occupation suspends operations; longest shutdown in the mine's history at the time.",
     "https://www.mining.com/web/peru-communities-say-will-grant-truce-allow-las-bambas-mine-restart/"),
    ("2023-11-28", "exact", "copper", "mine_closure", +1, +1,
     "Panama Supreme Court rules Cobre Panama concession unconstitutional",
     "Ruling forces shutdown of First Quantum's Cobre Panama (~1% of global copper); copper supply outlook tightens.",
     "https://feeds.bbci.co.uk/news/world-latin-america-67565315"),
    ("2023-12-08", "exact", "copper", "mine_closure", +1, +1,
     "Panama formally orders First Quantum to shut Cobre Panama",
     "Government orders end to all extraction, processing, export and sales at the $10bn mine.",
     "https://www.bloomberg.com/news/articles/2023-12-08/panama-formally-orders-first-quantum-to-shut-down-flagship-copper-mine"),
    ("2024-05-20", "approx", "copper", "price_print", +1, +1,
     "Copper hits record high on COMEX short squeeze",
     "Ultra-low COMEX inventories trigger a rare short squeeze; copper prints an all-time high (~$11,257/t COMEX) in late May 2024.",
     "https://www.fastmarkets.com/insights/lme-coppers-all-time-high-aided-by-funds-positioning-comex-squeeze-on-shorts/"),
    ("2025-07-31", "exact", "copper", "mine_accident", +1, +1,
     "Codelco El Teniente tunnel collapse (fatal); guidance cut",
     "Collapse at Codelco's most profitable mine kills six, takes mining/smelting offline; Codelco cuts 2025 output guidance (~48kt loss).",
     "https://www.mining-technology.com/news/codelco-el-teniente-copper-mine/"),

    # ── PGM (PALLADIUM / PLATINUM) ────────────────────────────────────────
    ("2014-01-23", "exact", "platinum", "labor_strike", +1, +1,
     "South African platinum strike begins (5 months, ~half global Pt supply)",
     "~70,000 AMCU workers strike at Amplats/Implats/Lonmin from 23 Jan 2014 until 24 Jun 2014 — the longest wage strike in SA history.",
     "https://en.wikipedia.org/wiki/2014_South_African_platinum_strike"),
    ("2022-02-24", "exact", "palladium", "sanctions_risk", +1, +1,
     "Russia invades Ukraine — palladium supply-risk spike",
     "Nornickel supplies ~25-30% of world palladium / ~10% platinum; invasion drives a sharp PGM supply-risk rally (Pd record ~$3,380 in early Mar).",
     "https://www.sfa-oxford.com/market-news-and-insights/sfa-initial-analysis-of-the-impact-on-pgms-from-russia-ukraine-action/"),
    ("2022-04-08", "exact", "palladium", "sanctions", +1, +1,
     "LPPM suspends newly refined Russian platinum & palladium",
     "London market blocks newly refined Russian Pt/Pd, disrupting PGM supply chains.",
     "https://www.mining.com/web/london-market-blocks-newly-refined-russian-platinum-and-palladium/"),
    ("2023-09-05", "exact", "platinum", "power_crisis", +1, 0,
     "South Africa escalates to Stage 6 load shedding 'until further notice'",
     "Eskom blackouts threaten PGM output (Sibanye saw up to -20% SA PGM in 2023); supports price but cuts producers' own volumes.",
     "https://www.dailymaverick.co.za/article/2023-09-04-sa-implements-stage-6-load-shedding-until-further-notice/"),
    ("2024-02-19", "exact", "palladium", "capex_cut", -1, -1,
     "Amplats announces ~3,700 job cuts as PGM prices plunge",
     "Anglo American Platinum restructures after a 71% profit drop driven by a 35% fall in the PGM basket (esp. palladium/rhodium).",
     "https://www.bloomberg.com/news/articles/2024-02-19/amplats-plans-restructure-that-may-affect-about-3-700-jobs"),
]

FIELDS = ["event_id", "event_date", "date_precision", "metal", "event_type",
          "metal_price_dir", "miner_equity_dir", "exposed_tickers",
          "title", "description", "source_url"]


def build_rows():
    rows = []
    for i, (date, prec, metal, etype, mdir, edir, title, desc, url) in enumerate(EVENTS, 1):
        rows.append({
            "event_id": f"EVT{i:03d}",
            "event_date": date,
            "date_precision": prec,
            "metal": metal,
            "event_type": etype,
            "metal_price_dir": mdir,
            "miner_equity_dir": edir,
            "exposed_tickers": EXPOSED[metal],
            "title": title,
            "description": desc,
            "source_url": url,
        })
    rows.sort(key=lambda r: r["event_date"])
    return rows


def main():
    rows = build_rows()

    master = os.path.join(HERE, "catalyst_events.csv")
    with open(master, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    by_metal = {}
    for r in rows:
        by_metal.setdefault(r["metal"], []).append(r)
    for metal, mrows in by_metal.items():
        path = os.path.join(PER_METAL_DIR, f"{metal}_events.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(mrows)

    print(f"Wrote {len(rows)} events -> {master}")
    for metal, mrows in sorted(by_metal.items()):
        print(f"  {metal:<10} {len(mrows)} events -> catalysts/{metal}_events.csv")


if __name__ == "__main__":
    main()
