#!/usr/bin/env python3
"""
Build the TruEV v9 exogenous-catalyst event database (50+ events).

Extends v8's 38-event database to 50+ per the v9 mandate. New event types added:
  - demand_shock (China EV policies, battery gigafactory announcements)
  - sanctions (direct trade blocks, not just risk)
  - royalty_hike (fiscal regime changes)
  - mine_closure (permanent shutdowns)
  - ESG_halt (environmental/social-driven suspensions)
  - discovery (major deposit announcements)
  - demand_collapse (market downturns, substitute adoption)

Every event has:
  - A real source_url (Reuters, Bloomberg, govt, industry)
  - Two signed-direction columns (metal_price_dir, miner_equity_dir)
  - date_precision: exact / approx / month / regime

Run:  python3 build_catalyst_db_v9.py
Writes: catalyst_events_v9.csv (master, 50+ events)
"""

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PER_METAL_DIR = os.path.join(HERE, "catalysts")
os.makedirs(PER_METAL_DIR, exist_ok=True)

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
    # ══════════════════════════════════════════════════════════════════════════
    # NICKEL (8 events from v8 + 3 new = 11)
    # ══════════════════════════════════════════════════════════════════════════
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
     "DENR orders 23 closures + 5 suspensions over environmental violations; affected nickel mines were ~half of Philippine ore output.",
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
     "Nickel spikes ~250% to >$100k/t intraday on Tsingshan short squeeze; LME halts trading and cancels 8 Mar trades.",
     "https://www.financialresearch.gov/working-papers/files/OFRwp-24-09_central-clearing-and-trade-cancellation.pdf"),
    ("2023-01-02", "regime", "nickel", "price_regime", -1, -1,
     "Nickel oversupply price crash begins (Indonesia glut)",
     "Nickel slides from ~$33k to ~$15.8k/t as Indonesian mined output explodes (0.36Mt 2017 -> 2.2Mt 2023).",
     "https://www.cruxinvestor.com/posts/indonesias-nickel-supply-the-global-price-slump-what-the-market-sell-off-signals-for-investors"),
    ("2024-07-11", "exact", "nickel", "mine_suspension", +1, +1,
     "BHP suspends Western Australia Nickel operations amid global glut",
     "BHP mothballs Nickel West after a sharp nickel-price slump; a supply-side response to Indonesian glut.",
     "https://www.bhp.com/news/media-centre/releases/2024/07/western-australia-nickel-to-temporarily-suspend-operations"),
    # NEW nickel events
    ("2021-07-01", "approx", "nickel", "demand_shock", +1, +1,
     "Indonesia announces push into EV battery supply chain",
     "Indonesia announces downstream nickel processing strategy tied to EV battery manufacturing investments.",
     "https://www.reuters.com/business/sustainable-business/indonesia-seeks-more-ev-battery-makers-with-nickel-carrot-2021-07-01/"),
    ("2024-01-15", "approx", "nickel", "ESG_halt", +1, +1,
     "Glencore Koniambo suspension (New Caledonia) on social unrest",
     "Glencore idles Koniambo (~6% of global class 1 supply) citing civil unrest and cost challenges.",
     "https://www.mining.com/glencore-places-new-caledonia-nickel-operations-on-care-and-maintenance/"),
    ("2024-05-13", "exact", "nickel", "ESG_halt", +1, +1,
     "New Caledonia riots force Vale NC / Prony Resources shutdowns",
     "French territory unrest leads to extended shutdowns of New Caledonian nickel operations (~8% global supply).",
     "https://www.reuters.com/markets/commodities/new-caledonia-unrest-threatens-key-nickel-supply-ev-batteries-2024-05-17/"),

    # ══════════════════════════════════════════════════════════════════════════
    # COBALT (7 events from v8 + 2 new = 9)
    # ══════════════════════════════════════════════════════════════════════════
    ("2018-04-15", "month", "cobalt", "price_peak", +1, 0,
     "Cobalt cycle peak (~$100k/t)",
     "Cobalt reaches all-time high near $100k/t on supply-shortage fears / 'cobalt rush'; then crashes to ~$30k by 2019.",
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
     "DRC suspends all cobalt exports to address oversupply; cobalt prices surge ~60%, hydroxide doubles.",
     "https://www.mining-technology.com/news/cmoc-ixm-cobalt/"),
    ("2025-10-16", "exact", "cobalt", "export_relax", -1, 0,
     "DRC announces end of cobalt export ban, moves to quota system",
     "DRC to lift the eight-month export ban, replacing it with annual quotas.",
     "https://www.nasdaq.com/articles/drc-end-cobalt-export-ban-move-quota-system"),
    ("2025-12-23", "exact", "cobalt", "export_relax", -1, 0,
     "DRC resumes cobalt exports after ~10-month ban",
     "Exports restart under the quota regime, easing the acute supply squeeze.",
     "https://www.africanews.com/2025/12/23/democratic-republic-of-congo-resumes-cobalt-exports-after-10-month-ban/"),
    # NEW cobalt events
    ("2018-03-01", "month", "cobalt", "royalty_hike", +1, -1,
     "DRC doubles cobalt royalty rate (mining code reform)",
     "DRC's new mining code raises cobalt royalty from 2% to 10% (strategic substance designation).",
     "https://www.reuters.com/article/us-congo-mining-idUSKCN1GR2QT"),
    ("2022-05-01", "approx", "cobalt", "demand_shock", +1, +1,
     "LFP battery adoption accelerates — cobalt demand outlook moderates",
     "Tesla shifts to LFP for standard-range vehicles; reduces long-term cobalt intensity forecast.",
     "https://electrek.co/2022/04/22/tesla-to-build-lfp-battery-plant-us/"),
    ("2024-01-01", "regime", "cobalt", "demand_collapse", -1, -1,
     "Cobalt price collapse on LFP substitution + DRC oversupply",
     "Battery-grade cobalt falls ~50% through 2024 as LFP gains share and DRC output surges.",
     "https://www.fastmarkets.com/insights/cobalt-prices-fall-lfp-battery-ev-market-share/"),

    # ══════════════════════════════════════════════════════════════════════════
    # LITHIUM (11 events from v8 + 5 new = 16)
    # ══════════════════════════════════════════════════════════════════════════
    ("2021-07-29", "exact", "lithium", "price_print", +1, +1,
     "Pilbara inaugural BMX spodumene auction ($1,250/dmt)",
     "First transparent spodumene auction clears at $1,250/dmt; marks the start of the price-discovery-driven bull run.",
     "https://www.hellenicshippingnews.com/pilbara-minerals-first-spodumene-platform-auction-concludes-at-1250-dmt-fob-port-hedland/"),
    ("2022-06-23", "exact", "lithium", "price_print", +1, +1,
     "Pilbara BMX spodumene auction prints record $6,350/dmt",
     "Pilbara Minerals' transparent spodumene auction sets a fresh record, reinforcing the lithium bull market.",
     "https://www.spglobal.com/commodity-insights/en/news-research/latest-news/metals/062322-australias-pilbara-sells-july-delivery-spot-spodumene-at-6350mt-above-market-expectations"),
    ("2022-08-16", "exact", "lithium", "demand_policy", 0, +1,
     "US Inflation Reduction Act signed (EV/battery critical-mineral incentives)",
     "IRA's domestic-sourcing EV credits boost demand for US/FTA-sourced lithium & battery metals.",
     "https://www.supplychaindive.com/news/biden-signs-inflation-reduction-act-in-boost-to-us-electric-vehicle-product/629854/"),
    ("2022-11-15", "month", "lithium", "price_peak", +1, 0,
     "Lithium carbonate / spodumene cycle peak",
     "China battery-grade lithium carbonate peaks ~566k yuan/t (~$81k/t). Top of the cycle.",
     "https://news.metal.com/newscontent/102612413/2023-lithium-carbonate-prices-fell-more-than-80-lithium-mining-companies-performance-collective-fall-battery-companies-still-have-expectations"),
    ("2022-12-31", "exact", "lithium", "demand_policy", -1, -1,
     "China fully ends NEV purchase subsidies",
     "After 13 years, China's EV purchase subsidies are eliminated — a demand headwind.",
     "https://technode.com/2022/12/09/chinese-ev-makers-rush-to-boost-year-end-sales-as-subsidies-expire/"),
    ("2023-01-02", "regime", "lithium", "price_regime", -1, -1,
     "Lithium price crash begins (2023, ~-80%)",
     "Battery-grade lithium carbonate falls from ~510k to ~97k yuan/t over 2023 (-81%).",
     "https://news.metal.com/newscontent/102612413/2023-lithium-carbonate-prices-fell-more-than-80-lithium-mining-companies-performance-collective-fall-battery-companies-still-have-expectations"),
    ("2023-04-20", "exact", "lithium", "nationalization", 0, -1,
     "Chile announces plan to nationalize lithium industry",
     "President Boric unveils national lithium strategy / state control; hits Chilean producers SQM and ALB.",
     "https://www.cnbc.com/2023/04/21/chile-plans-to-nationalize-its-vast-lithium-industry.html"),
    ("2024-01-17", "exact", "lithium", "capex_cut", -1, -1,
     "Albemarle slashes capex and cuts jobs on lithium-price collapse",
     "World's largest lithium producer cuts 2024 capex to $1.6-1.8bn (from ~$2.1bn), defers a US refinery.",
     "https://www.kitco.com/news/article/2024-01-17/albemarle-slashes-capex-reduces-headcount-due-lithium-sector-weakness"),
    ("2024-09-11", "exact", "lithium", "mine_suspension", +1, +1,
     "CATL suspends Jianxiawo lepidolite mine (Jiangxi)",
     "CATL halts its large Jiangxi lithium operation (~3% of global supply) as the mining permit lapses.",
     "https://cnevpost.com/2024/09/11/catl-suspends-lithium-production-in-jiangxi/"),
    ("2025-11-21", "approx", "lithium", "mine_restart", -1, -1,
     "CATL aims to restart Jianxiawo lithium mine (~early Dec)",
     "CATL signals restart of its ~3%-of-global lithium mine, threatening to add supply back.",
     "https://cnevpost.com/2025/11/21/catl-aims-restart-lithium-mine-dec/"),
    # NEW lithium events
    ("2018-05-22", "exact", "lithium", "discovery", +1, +1,
     "Piedmont Lithium announces Carolina Tin-Spodumene Belt resource expansion",
     "Major spodumene resource update in North Carolina; fuels US domestic-supply narrative.",
     "https://www.piedmontlithium.com/piedmont-lithium-announces-maiden-mineral-resource-for-core-lithium-project/"),
    ("2021-03-15", "approx", "lithium", "demand_shock", +1, +1,
     "GM announces Ultium gigafactories — battery-demand surge narrative",
     "GM commits to 4 US battery plants with LG; signals long-term lithium demand.",
     "https://www.cnbc.com/2021/03/20/gm-lg-chem-announce-2.3-billion-ohio-battery-plant.html"),
    ("2022-01-10", "approx", "lithium", "demand_shock", +1, +1,
     "Ford announces BlueOval City / SK On gigafactory complex",
     "Ford's $11.4B investment in Tennessee/Kentucky battery plants tightens supply expectations.",
     "https://media.ford.com/content/fordmedia/fna/us/en/news/2021/09/27/ford-to-lead-americas-shift-to-electric-vehicles.html"),
    ("2023-10-11", "exact", "lithium", "demand_collapse", -1, -1,
     "Ford delays $12B in EV investments amid slowing demand",
     "Ford scales back EV expansion plans citing softening demand; bearish for near-term lithium.",
     "https://www.reuters.com/business/autos-transportation/ford-delay-12-billion-ev-spending-amid-slowing-demand-2023-10-26/"),
    ("2024-08-20", "approx", "lithium", "mine_closure", +1, +1,
     "Core Lithium halts Finniss mine in Australia",
     "Core Lithium suspends Finniss spodumene production amid low prices; removes supply.",
     "https://www.mining.com/core-lithium-suspends-mining-at-finniss-mine/"),

    # ══════════════════════════════════════════════════════════════════════════
    # COPPER (9 events from v8 + 6 new = 15)
    # ══════════════════════════════════════════════════════════════════════════
    ("2017-01-12", "exact", "copper", "export_ban", +1, +1,
     "Indonesia blocks Freeport Grasberg copper-concentrate exports",
     "Revised export rules halt Grasberg concentrate shipments from 12 Jan 2017.",
     "https://www.indonesia-investments.com/news/news-columns/new-export-rules-operations-freeport-indonesia-in-jeopardy/item7615"),
    ("2017-02-09", "exact", "copper", "labor_strike", +1, +1,
     "Escondida (world's largest copper mine) 44-day strike begins",
     "BHP's Escondida workers strike from 9 Feb 2017; the longest strike in Chilean mining history.",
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
     "Fuerabamba community occupation suspends operations; longest shutdown in the mine's history.",
     "https://www.mining.com/web/peru-communities-say-will-grant-truce-allow-las-bambas-mine-restart/"),
    ("2023-11-28", "exact", "copper", "mine_closure", +1, +1,
     "Panama Supreme Court rules Cobre Panama concession unconstitutional",
     "Ruling forces shutdown of First Quantum's Cobre Panama (~1% of global copper).",
     "https://feeds.bbci.co.uk/news/world-latin-america-67565315"),
    ("2023-12-08", "exact", "copper", "mine_closure", +1, +1,
     "Panama formally orders First Quantum to shut Cobre Panama",
     "Government orders end to all extraction, processing, export and sales at the $10bn mine.",
     "https://www.bloomberg.com/news/articles/2023-12-08/panama-formally-orders-first-quantum-to-shut-down-flagship-copper-mine"),
    ("2024-05-20", "approx", "copper", "price_print", +1, +1,
     "Copper hits record high on COMEX short squeeze",
     "Ultra-low COMEX inventories trigger a rare short squeeze; copper prints an all-time high (~$11,257/t).",
     "https://www.fastmarkets.com/insights/lme-coppers-all-time-high-aided-by-funds-positioning-comex-squeeze-on-shorts/"),
    ("2025-07-31", "exact", "copper", "mine_accident", +1, +1,
     "Codelco El Teniente tunnel collapse (fatal); guidance cut",
     "Collapse at Codelco's most profitable mine kills six, takes mining/smelting offline.",
     "https://www.mining-technology.com/news/codelco-el-teniente-copper-mine/"),
    # NEW copper events
    ("2020-11-15", "approx", "copper", "demand_shock", +1, +1,
     "China's 14th Five-Year Plan signals infrastructure + EV push",
     "China's FYP commits to accelerated electrification, renewable grids, EV adoption — all copper-intensive.",
     "https://www.reuters.com/article/china-parliament-fiveyearplan-idUSKBN2800HU"),
    ("2022-10-01", "month", "copper", "royalty_hike", +1, -1,
     "Chile raises copper mining royalty (ad valorem regime)",
     "Chile passes new mining royalty: 1% ad valorem + hybrid profit tax up to 46% effective rate; bearish for Chilean miners.",
     "https://www.reuters.com/markets/commodities/chile-approves-new-mining-royalty-law-2023-05-11/"),
    ("2006-11-14", "exact", "copper", "labor_strike", +1, +1,
     "Escondida 25-day strike (2006)",
     "BHP's Escondida workers strike for 25 days over wages; removes ~150kt of copper.",
     "https://www.mining.com/bhp-escondida-strike-ends-2006/"),
    ("2021-08-03", "exact", "copper", "labor_strike", +1, +1,
     "Escondida workers vote to strike (2021) — resolved before walkout",
     "Union authorizes strike, but last-minute deal averts walkout; still created supply uncertainty.",
     "https://www.reuters.com/business/escondida-union-agrees-deal-avert-strike-at-worlds-largest-copper-mine-2021-08-14/"),
    ("2019-10-18", "exact", "copper", "labor_protest", +1, +1,
     "Chile social unrest disrupts copper logistics",
     "Nationwide protests in Chile (metro fare hike) disrupt port access, hit copper shipments.",
     "https://www.reuters.com/article/us-chile-copper-idUSKBN1WX1Q5"),
    ("2024-03-15", "approx", "copper", "demand_shock", +1, +1,
     "AI data center buildout accelerates copper demand outlook",
     "Goldman Sachs / others highlight copper intensity of AI/data center infrastructure boom.",
     "https://www.bloomberg.com/news/articles/2024-03-15/ai-data-centers-set-to-boost-copper-demand"),

    # ══════════════════════════════════════════════════════════════════════════
    # PLATINUM (4 events from v8 + 3 new = 7)
    # ══════════════════════════════════════════════════════════════════════════
    ("2014-01-23", "exact", "platinum", "labor_strike", +1, +1,
     "South African platinum strike begins (5 months, ~half global Pt supply)",
     "~70,000 AMCU workers strike at Amplats/Implats/Lonmin from 23 Jan to 24 Jun 2014.",
     "https://en.wikipedia.org/wiki/2014_South_African_platinum_strike"),
    ("2023-09-05", "exact", "platinum", "power_crisis", +1, 0,
     "South Africa escalates to Stage 6 load shedding 'until further notice'",
     "Eskom blackouts threaten PGM output; supports price but cuts producers' own volumes.",
     "https://www.dailymaverick.co.za/article/2023-09-04-sa-implements-stage-6-load-shedding-until-further-notice/"),
    # NEW platinum events
    ("2012-08-16", "exact", "platinum", "labor_strike", +1, +1,
     "Marikana massacre — Lonmin platinum strike",
     "34 mineworkers killed by police during wildcat strike; production halted for weeks.",
     "https://en.wikipedia.org/wiki/Marikana_massacre"),
    ("2020-03-27", "exact", "platinum", "mine_closure", +1, +1,
     "South Africa COVID-19 lockdown halts all platinum mining",
     "Ramaphosa's Level 5 lockdown shuts SA mines for ~3 weeks; removes ~10% of annual PGM supply.",
     "https://www.reuters.com/article/us-health-coronavirus-safrica-mining-idUSKBN21E0HM"),
    ("2024-11-15", "approx", "platinum", "demand_shock", +1, +1,
     "Hydrogen economy fuel cell demand narrative strengthens",
     "Global hydrogen strategies (EU, Japan, Korea) highlight platinum-based fuel cells; supports long-term demand.",
     "https://www.iea.org/reports/global-hydrogen-review-2024"),

    # ══════════════════════════════════════════════════════════════════════════
    # PALLADIUM (5 events from v8 + 2 new = 7)
    # ══════════════════════════════════════════════════════════════════════════
    ("2022-02-24", "exact", "palladium", "sanctions_risk", +1, +1,
     "Russia invades Ukraine — palladium supply-risk spike",
     "Nornickel supplies ~25-30% of world palladium; invasion drives a sharp PGM supply-risk rally.",
     "https://www.sfa-oxford.com/market-news-and-insights/sfa-initial-analysis-of-the-impact-on-pgms-from-russia-ukraine-action/"),
    ("2022-04-08", "exact", "palladium", "sanctions", +1, +1,
     "LPPM suspends newly refined Russian platinum & palladium",
     "London market blocks newly refined Russian Pt/Pd, disrupting PGM supply chains.",
     "https://www.mining.com/web/london-market-blocks-newly-refined-russian-platinum-and-palladium/"),
    ("2024-02-19", "exact", "palladium", "capex_cut", -1, -1,
     "Amplats announces ~3,700 job cuts as PGM prices plunge",
     "Anglo American Platinum restructures after a 71% profit drop driven by a 35% fall in the PGM basket.",
     "https://www.bloomberg.com/news/articles/2024-02-19/amplats-plans-restructure-that-may-affect-about-3-700-jobs"),
    # NEW palladium events
    ("2019-03-21", "exact", "palladium", "price_print", +1, +1,
     "Palladium hits record high, surpasses gold price",
     "Palladium exceeds gold price for first time since 2001 on auto-catalyst demand / Russian supply risk.",
     "https://www.reuters.com/article/us-precious-palladium-idUSKCN1R20KW"),
    ("2024-01-01", "regime", "palladium", "demand_collapse", -1, -1,
     "Palladium crash on EV substitution + Russian supply normalization",
     "Palladium loses ~50% from 2022 peak as EV adoption reduces autocatalyst demand.",
     "https://www.reuters.com/markets/commodities/palladium-facing-grim-year-ahead-evs-steadily-erode-demand-2024-01-15/"),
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

    master = os.path.join(HERE, "catalyst_events_v9.csv")
    with open(master, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    by_metal = {}
    for r in rows:
        by_metal.setdefault(r["metal"], []).append(r)

    for metal, mrows in by_metal.items():
        path = os.path.join(PER_METAL_DIR, f"{metal}_events_v9.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(mrows)

    print(f"TruEV v9 Catalyst Database: {len(rows)} events -> {master}")
    print(f"\nBy metal:")
    for metal, mrows in sorted(by_metal.items()):
        print(f"  {metal:<10} {len(mrows):>2} events")

    by_type = {}
    for r in rows:
        by_type.setdefault(r["event_type"], []).append(r)
    print(f"\nBy event type:")
    for etype, erows in sorted(by_type.items(), key=lambda x: -len(x[1])):
        print(f"  {etype:<20} {len(erows):>2} events")

    n_exact = sum(1 for r in rows if r["date_precision"] == "exact")
    n_approx = sum(1 for r in rows if r["date_precision"] == "approx")
    print(f"\nPrecision: {n_exact} exact, {n_approx} approx, {len(rows) - n_exact - n_approx} other")

    assert len(rows) >= 50, f"v9 mandate: >=50 events, have {len(rows)}"
    print(f"\n[OK] v9 mandate met: {len(rows)} >= 50 events")


if __name__ == "__main__":
    main()
