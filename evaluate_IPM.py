"""
evaluate_IPM_.py
================
Cranfield-style evaluation pipeline for the ISRG study.
Manuscript : IPM-D-26-03777
Corpus     : opac_mzu_master.csv  (1,452 records)
Queries    : 90  (Tier 3 × 30, Tier 2 × 40, Tier 1 × 20)
Systems    : 14  (imported from retrieval_core.py)
Relevance  : 3-level  (2=Relevant · 1=Partially Relevant · 0=Non-Relevant)
Evaluators : 2 (parallel terminal input, live weighted Cohen's κ)
Metrics    : NDCG@5, NDCG@10, MAP, MRR, P@5, Recall@10,
             Success@5, ERR@10, bpref, Zero-result rate
Stats      : Paired t-test, Wilcoxon, McNemar, BH-FDR correction

HOW TO RUN
----------
Step 1 — generate ranked lists (no judging yet, fast):
    python evaluate_IPM_.py --mode stub

Step 2 — open dual-evaluator judging UI:
    python evaluate_IPM_.py --mode judge

Step 3 — compute all metrics after judging:
    python evaluate_IPM_.py --mode metrics

Step 4 — re-run metrics from saved judgements (no retrieval needed):
    python evaluate_IPM_.py --mode metrics --skip-retrieval

Optional flags:
    --corpus   path to CSV       (default: opac_mzu_master.csv)
    --topk     int               (default: 10)
    --ollama   model name        (default: llama2)
    --no-llm   skip LLM systems  (faster for initial runs)
"""

import os, re, sys, json, math, argparse, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── import shared engine ───────────────────────────────────────────────────────
try:
    from retrieval_core import (
        ALL_SYSTEMS, detect_language, get_cgvb_variants,
        load_backend, run_system,
    )
except ImportError:
    sys.exit(
        "\n  ERROR: retrieval_core.py not found in the same directory.\n"
        "  Place retrieval_core.py next to evaluate_IPM_.py and re-run.\n"
    )

LLM_SYSTEMS = {s for s in ALL_SYSTEMS if "LLM" in s}

# ══════════════════════════════════════════════════════════════════════════════
# 90-QUERY SET
# ══════════════════════════════════════════════════════════════════════════════
QUERY_SET = [
    # ── TIER 3 (A01–A30): ISRG gap ───────────────────────────────────────────
    # User has English concept; OPAC indexed in Mizo — maximum divergence
    ("A01","tier_3","communal ethics and selflessness"),
    ("A02","tier_3","folk religion and indigenous belief"),
    ("A03","tier_3","community work and collective cooperation"),
    ("A04","tier_3","social honour and community respect"),
    ("A05","tier_3","Christian congregation church community"),
    ("A06","tier_3","God divinity and spiritual belief"),
    ("A07","tier_3","freedom autonomy and self-determination"),
    ("A08","tier_3","ethnic identity and peoplehood"),
    ("A09","tier_3","historical accounts and chronicles"),
    ("A10","tier_3","social association and communal participation"),
    ("A11","tier_3","spirit soul and spiritual essence"),
    ("A12","tier_3","worship prayer and devotional practice"),
    ("A13","tier_3","solidarity mutual aid and self-sacrifice"),
    ("A14","tier_3","indigenous customary law and tribal norms"),
    ("A15","tier_3","marriage customs and matrimonial practices"),
    ("A16","tier_3","traditional songs music and oral performance"),
    ("A17","tier_3","prose fiction and narrative writing tradition"),
    ("A18","tier_3","chiefs rulers and traditional authority"),
    ("A19","tier_3","Bible study and Christian scripture reading"),
    ("A20","tier_3","grammar and linguistic structure of local language"),
    ("A21","tier_3","revival movement and spiritual awakening"),
    ("A22","tier_3","youth association and young people organisation"),
    ("A23","tier_3","devotional literature and Christian living"),
    ("A24","tier_3","encyclopaedia of local region and people"),
    ("A25","tier_3","genealogy lineage and ancestry records"),
    ("A26","tier_3","conflict insurgency and armed resistance"),
    ("A27","tier_3","independence struggle and political movement"),
    ("A28","tier_3","philosophy worldview and ethical thought"),
    ("A29","tier_3","love romance and personal narrative"),
    ("A30","tier_3","children stories and juvenile literature"),
    # ── TIER 2 (B01–B40): cross-lingual partial match ────────────────────────
    # User partially knows OPAC vocabulary — moderate divergence
    ("B01","tier_2","mizo culture"),
    ("B02","tier_2","mizo religion"),
    ("B03","tier_2","mizo tradition"),
    ("B04","tier_2","mizo society"),
    ("B05","tier_2","mizo history"),
    ("B06","tier_2","mizo literature"),
    ("B07","tier_2","mizo music"),
    ("B08","tier_2","mizo people"),
    ("B09","tier_2","mizo ethics"),
    ("B10","tier_2","mizo church"),
    ("B11","tier_2","mizo christianity"),
    ("B12","tier_2","mizo language"),
    ("B13","tier_2","social life of Mizo people"),
    ("B14","tier_2","community solidarity"),
    ("B15","tier_2","development of public library in Mizoram"),
    ("B16","tier_2","Mizo Christianity"),
    ("B17","tier_2","indigenous knowledge Mizoram"),
    ("B18","tier_2","tribal culture northeast india"),
    ("B19","tier_2","community development Mizoram"),
    ("B20","tier_2","freedom and identity Mizo"),
    ("B21","tier_2","Mizo oral literature"),
    ("B22","tier_2","northeast india religion"),
    ("B23","tier_2","Mizoram church history"),
    ("B24","tier_2","Mizo belief system"),
    ("B25","tier_2","traditional knowledge Mizo people"),
    ("B26","tier_2","Mizoram social organisation"),
    ("B27","tier_2","Mizo community values"),
    ("B28","tier_2","Mizo folk tales and storytelling"),
    ("B29","tier_2","Mizo drama and theatre"),
    ("B30","tier_2","Mizo poetry and verse"),
    ("B31","tier_2","Mizo women and gender roles"),
    ("B32","tier_2","Mizo marriage and family"),
    ("B33","tier_2","Mizo kings and traditional rulers"),
    ("B34","tier_2","Mizo conflict and independence"),
    ("B35","tier_2","Mizo education and schools"),
    ("B36","tier_2","Mizo biography and life stories"),
    ("B37","tier_2","Mizo humor and satire"),
    ("B38","tier_2","Mizo children literature"),
    ("B39","tier_2","Mizoram geography and environment"),
    ("B40","tier_2","Mizo genealogy and lineage"),
    # ── TIER 1 (C01–C20): full vocab match / control ─────────────────────────
    # User knows exact OPAC vocabulary — tests control-query reversal
    ("C01","tier_1","Mizo chanchin"),
    ("C02","tier_1","Mizo church politics religion"),
    ("C03","tier_1","Public library India Mizoram development"),
    ("C04","tier_1","Mizo national front"),
    ("C05","tier_1","History of Mizo literature"),
    ("C06","tier_1","Mizo tawng grammar"),
    ("C07","tier_1","Mizo inneih"),
    ("C08","tier_1","Encyclopaedia of Mizoram"),
    ("C09","tier_1","Mizo hnam dan"),
    ("C10","tier_1","Mizoram district gazetteers"),
    ("C11","tier_1","Mizo miziaa Pathian thu"),
    ("C12","tier_1","YMA history"),
    ("C13","tier_1","Mizo thu leh hla"),
    ("C14","tier_1","Mizo lalte chanchin"),
    ("C15","tier_1","Mizo Bible Zirna"),
    ("C16","tier_1","Mizo culture"),
    ("C17","tier_1","tribal religion Mizoram"),
    ("C18","tier_1","Mizo poetry criticism"),
    ("C19","tier_1","Mizoram church history"),
    ("C20","tier_1","Mizo ethos social customs"),
]

assert len(QUERY_SET) == 90, f"Expected 90 queries, got {len(QUERY_SET)}"
assert sum(1 for _,t,_ in QUERY_SET if t=="tier_3") == 30
assert sum(1 for _,t,_ in QUERY_SET if t=="tier_2") == 40
assert sum(1 for _,t,_ in QUERY_SET if t=="tier_1") == 20

# ══════════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════════
RESULTS      = Path("results")
RANKED_JSON  = RESULTS / "ranked_lists.json"
RANKED_CSV   = RESULTS / "per_query_ranked_lists.csv"
JUDGED_JSON  = RESULTS / "relevance_judgements.json"
METRICS_CSV  = RESULTS / "per_query_metrics.csv"
AGG_CSV      = RESULTS / "aggregated_metrics.csv"
STATS_CSV    = RESULTS / "statistical_tests.csv"
KAPPA_JSON   = RESULTS / "inter_rater_kappa.json"

def _save(path, data):
    RESULTS.mkdir(exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))

def _load(path, default=None):
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text())
    return default if default is not None else {}

# ══════════════════════════════════════════════════════════════════════════════
# CORPUS LOADING  (mirrors app.py exactly)
# ══════════════════════════════════════════════════════════════════════════════
def load_corpus(csv_path="opac_mzu_master.csv"):
    for fname in [csv_path, "opac_mzu_master.csv", "opac_demo.csv"]:
        if os.path.exists(fname):
            df = pd.read_csv(fname)
            print(f"  Corpus: {fname}  ({len(df)} records)")
            break
    else:
        sys.exit(f"  Corpus file not found: {csv_path}")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    for col in ["title","author","subjects","notes_contents",
                "language","call_no","subtitle","category","pub_year"]:
        if col not in df.columns: df[col] = ""
        df[col] = df[col].fillna("")
    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)
    # EXACT same formula as app.py
    df["semantic_text"] = (
        (df["title"].fillna("") + " ") * 3 +
        (df["subjects"].fillna("") + " ") * 2 +
        df["notes_contents"].fillna("") + " " +
        df["author"].fillna("")
    )
    return df

# ══════════════════════════════════════════════════════════════════════════════
# RETRIEVAL — wraps retrieval_core.run_system
# run_system returns a DataFrame; we extract title list for storage
# ══════════════════════════════════════════════════════════════════════════════
def retrieve(name, query, lang_info, df, models, top_k, ollama_model):
    """Call retrieval_core.run_system and return list of titles."""
    result = run_system(
        name, query, lang_info, df, models,
        top_k=top_k,
        ollama_model=ollama_model,
        ollama_url="http://localhost:11434",
    )
    # retrieval_core returns a list of titles
    if isinstance(result, list):
        return result
    # app.py style returns a DataFrame
    if hasattr(result, "empty"):
        if result.empty:
            return []
        return result["title"].tolist()
    return []

# ══════════════════════════════════════════════════════════════════════════════
# RANKED LISTS CSV
# ══════════════════════════════════════════════════════════════════════════════
def save_ranked_csv(ranked_lists, df, systems):
    rows = []
    for qid, tier, text in QUERY_SET:
        for sys_name in systems:
            code = f"S{str(ALL_SYSTEMS.index(sys_name)+1).zfill(2)}"
            results = ranked_lists.get(qid, {}).get(sys_name, [])
            if not results:
                rows.append({
                    "query_id":qid,"tier":tier,"query_text":text,
                    "system":sys_name,"system_code":code,
                    "rank":None,"title":"[NO RESULTS]",
                    "author":"","language":"","subjects":"","call_no":"",
                })
                continue
            for rank, title in enumerate(results, 1):
                m = df[df["title"]==title]
                meta = m.iloc[0] if not m.empty else None
                rows.append({
                    "query_id":qid,"tier":tier,"query_text":text,
                    "system":sys_name,"system_code":code,"rank":rank,
                    "title":title,
                    "author":   meta["author"]   if meta is not None else "",
                    "language": meta["language"] if meta is not None else "",
                    "subjects": meta["subjects"] if meta is not None else "",
                    "call_no":  meta["call_no"]  if meta is not None else "",
                })
    out = pd.DataFrame(rows)
    out.to_csv(RANKED_CSV, index=False)
    print(f"  Ranked CSV: {RANKED_CSV}  ({len(out):,} rows, "
          f"{len([r for r in rows if r['rank']==1 and r['title']!='[NO RESULTS]']):,} results)")
    return out

# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION METRICS
# ══════════════════════════════════════════════════════════════════════════════
GAINS = {2: 3.0, 1: 1.0, 0: 0.0}   # graded gains for NDCG

def _rels(retrieved, judgements, min_score=1):
    """Binary relevance list from retrieved titles."""
    return [1 if judgements.get(t.lower().strip(),0) >= min_score else 0
            for t in retrieved]

def ndcg(retrieved, judgements, k):
    def dcg(rels):
        return sum(GAINS.get(r,0)/math.log2(i+2) for i,r in enumerate(rels[:k]))
    rels  = [judgements.get(t.lower().strip(),0) for t in retrieved[:k]]
    ideal = sorted(judgements.values(), reverse=True)
    idcg  = dcg(ideal)
    return dcg(rels)/idcg if idcg > 0 else 0.0

def map_score(retrieved, judgements):
    rel_set = {t for t,r in judgements.items() if r >= 1}
    n_rel   = len(rel_set)
    if n_rel == 0: return 0.0
    hits, s = 0, 0.0
    for i, t in enumerate(retrieved):
        if t.lower().strip() in rel_set:
            hits += 1
            s += hits / (i+1)
    return s / n_rel

def mrr(retrieved, judgements):
    fully = {t for t,r in judgements.items() if r == 2}
    for i, t in enumerate(retrieved):
        if t.lower().strip() in fully:
            return 1.0/(i+1)
    return 0.0

def precision_at_k(retrieved, judgements, k=5):
    return sum(_rels(retrieved, judgements)[:k]) / k

def recall_at_k(retrieved, judgements, k=10):
    n_rel = sum(1 for r in judgements.values() if r >= 1)
    if n_rel == 0: return 0.0
    return sum(_rels(retrieved, judgements)[:k]) / n_rel

def success_at_k(retrieved, judgements, k=5):
    return int(any(judgements.get(t.lower().strip(),0) >= 1
                   for t in retrieved[:k]))

def err_at_k(retrieved, judgements, k=10):
    prob, e = 1.0, 0.0
    for i, t in enumerate(retrieved[:k]):
        g = judgements.get(t.lower().strip(), 0)
        r = (2**g - 1) / 4.0   # max grade = 2
        e += prob * r / (i+1)
        prob *= (1-r)
    return e

def bpref(retrieved, judgements):
    rel_set    = {t for t,r in judgements.items() if r >= 1}
    nonrel_set = {t for t,r in judgements.items() if r == 0}
    R = len(rel_set)
    if R == 0: return 0.0
    n = min(R, len(nonrel_set)) or 1
    nr_seen, s = 0, 0.0
    for t in retrieved:
        tl = t.lower().strip()
        if tl in nonrel_set: nr_seen = min(nr_seen+1, n)
        if tl in rel_set:    s += 1 - nr_seen/n
    return s / R

def compute_metrics(retrieved, judgements):
    j = {t.lower().strip(): r for t,r in judgements.items()}
    return {
        "ndcg_at_5":    round(ndcg(retrieved, j, 5),  4),
        "ndcg_at_10":   round(ndcg(retrieved, j, 10), 4),
        "map":          round(map_score(retrieved, j), 4),
        "mrr":          round(mrr(retrieved, j), 4),
        "p_at_5":       round(precision_at_k(retrieved, j, 5), 4),
        "recall_at_10": round(recall_at_k(retrieved, j, 10), 4),
        "success_at_5": success_at_k(retrieved, j, 5),
        "err_at_10":    round(err_at_k(retrieved, j, 10), 4),
        "bpref":        round(bpref(retrieved, j), 4),
        "zero_result":  int(len(retrieved) == 0),
        "n_retrieved":  len(retrieved),
    }

METRIC_COLS = ["ndcg_at_5","ndcg_at_10","map","mrr","p_at_5",
               "recall_at_10","success_at_5","err_at_10","bpref","zero_result"]

# ══════════════════════════════════════════════════════════════════════════════
# WEIGHTED COHEN'S KAPPA  (linear weights, 3-level ordinal scale)
# ══════════════════════════════════════════════════════════════════════════════
def weighted_kappa(r1, r2, max_r=2):
    n = len(r1)
    if n == 0: return float("nan"), 0
    cats = list(range(max_r+1))
    k    = len(cats)
    W    = [[1 - abs(i-j)/(k-1) for j in cats] for i in cats]
    po   = sum(W[a][b] for a,b in zip(r1,r2)) / n
    p1   = [r1.count(c)/n for c in cats]
    p2   = [r2.count(c)/n for c in cats]
    pe   = sum(W[i][j]*p1[i]*p2[j] for i in range(k) for j in range(k))
    k_val = (po-pe)/(1-pe) if (1-pe) != 0 else float("nan")
    return round(k_val, 4), n

def kappa_label(k):
    if k >= 0.81: return "Almost perfect"
    if k >= 0.61: return "Substantial"
    if k >= 0.41: return "Moderate"
    if k >= 0.21: return "Fair"
    return "Slight / Poor"

# ══════════════════════════════════════════════════════════════════════════════
# STATISTICAL TESTS
# ══════════════════════════════════════════════════════════════════════════════
def run_stats(per_query_df):
    from scipy import stats as sp

    # Key pairwise comparisons
    pairs = [
        ("Keyword",        "BM25"),
        ("Keyword",        "MizBERT"),
        ("Keyword",        "BGE-M3"),
        ("Keyword",        "MizBERT + CGVB"),
        ("Keyword",        "BGE-M3 + CGVB"),
        ("BM25",           "MizBERT + CGVB"),
        ("BM25",           "BGE-M3 + CGVB"),
        ("MizBERT",        "MizBERT + CGVB"),
        ("BGE-M3",         "BGE-M3 + CGVB"),
        ("MizBERT + CGVB", "BGE-M3 + CGVB"),
        ("MizBERT",        "MizBERT + LLM-QE"),
        ("MizBERT",        "MizBERT + LLM-RR"),
        ("BGE-M3",         "BGE-M3 + LLM-QE"),
        ("BGE-M3",         "BGE-M3 + LLM-RR"),
        ("MizBERT + CGVB", "MizBERT + CGVB + LLM-RR"),
        ("BGE-M3 + CGVB",  "BGE-M3 + CGVB + LLM-RR"),
        ("MizBERT + LLM-QE", "MizBERT + CGVB + LLM-QE + LLM-RR"),
        ("BGE-M3 + LLM-QE",  "BGE-M3 + CGVB + LLM-QE + LLM-RR"),
        ("MizBERT + CGVB", "MizBERT + CGVB + LLM-QE + LLM-RR"),
        ("BGE-M3 + CGVB",  "BGE-M3 + CGVB + LLM-QE + LLM-RR"),
        ("MizBERT + CGVB + LLM-QE + LLM-RR",
         "BGE-M3 + CGVB + LLM-QE + LLM-RR"),
    ]
    tiers   = ["tier_3","tier_2","tier_1","overall"]
    metrics = ["ndcg_at_10","map","mrr","p_at_5","recall_at_10"]
    rows = []

    for tier in tiers:
        sub  = per_query_df if tier=="overall" else per_query_df[per_query_df["tier"]==tier]
        qids = sub["query_id"].unique()
        for sa, sb in pairs:
            for m in metrics:
                def vec(s):
                    return [sub[(sub["system"]==s)&(sub["query_id"]==q)][m].values[0]
                            for q in qids
                            if not sub[(sub["system"]==s)&(sub["query_id"]==q)].empty]
                va, vb = vec(sa), vec(sb)
                if len(va) < 3 or len(va) != len(vb): continue
                try:
                    t_s, t_p = sp.ttest_rel(va, vb)
                    w_s, w_p = (sp.wilcoxon(va, vb) if len(va)>=5
                                else (float("nan"), float("nan")))
                    d = t_s / math.sqrt(len(va))
                except Exception:
                    t_s=t_p=w_s=w_p=d=float("nan")
                # McNemar on success_at_5
                vs_a = [sub[(sub["system"]==sa)&(sub["query_id"]==q)]["success_at_5"].values[0]
                        for q in qids if not sub[(sub["system"]==sa)&(sub["query_id"]==q)].empty]
                vs_b = [sub[(sub["system"]==sb)&(sub["query_id"]==q)]["success_at_5"].values[0]
                        for q in qids if not sub[(sub["system"]==sb)&(sub["query_id"]==q)].empty]
                try:
                    from scipy.stats import chi2
                    n10 = sum(1 for a,b in zip(vs_a,vs_b) if a==1 and b==0)
                    n01 = sum(1 for a,b in zip(vs_a,vs_b) if a==0 and b==1)
                    nc  = n10+n01
                    mc  = (abs(n10-n01)-1)**2/nc if nc>0 else float("nan")
                    mp  = 1-chi2.cdf(mc,1)       if nc>0 else float("nan")
                except Exception:
                    mc=mp=float("nan")
                rows.append({
                    "tier":tier,"system_a":sa,"system_b":sb,"metric":m,
                    "n":len(va),"cohens_d":round(d,4),
                    "t_stat":round(t_s,4),"t_p":round(t_p,6),
                    "wilcoxon_p":round(w_p,6),
                    "mcnemar_chi2":round(mc,4),"mcnemar_p":round(mp,6),
                })

    stat_df = pd.DataFrame(rows)
    if not stat_df.empty and "t_p" in stat_df.columns:
        pvals = stat_df["t_p"].fillna(1.0).values
        m_tot = len(pvals)
        idx   = np.argsort(pvals)
        adj   = np.zeros(m_tot)
        for rank, i in enumerate(idx):
            adj[i] = min(1.0, pvals[i]*m_tot/(rank+1))
        for i in range(m_tot-2,-1,-1):
            adj[idx[i]] = min(adj[idx[i]], adj[idx[i+1]])
        stat_df["t_p_bh_adj"]    = np.round(adj, 6)
        stat_df["significant_05"] = stat_df["t_p_bh_adj"] < 0.05
    return stat_df

# ══════════════════════════════════════════════════════════════════════════════
# AGGREGATION
# ══════════════════════════════════════════════════════════════════════════════
def aggregate(per_query_df, systems):
    rows = []
    for tier in ["tier_3","tier_2","tier_1","overall"]:
        sub = per_query_df if tier=="overall" else per_query_df[per_query_df["tier"]==tier]
        for sys in systems:
            ss = sub[sub["system"]==sys]
            if ss.empty: continue
            code = f"S{str(ALL_SYSTEMS.index(sys)+1).zfill(2)}"
            row  = {"tier":tier,"system_code":code,"system":sys,
                    "n_queries":ss["query_id"].nunique()}
            for m in METRIC_COLS:
                row[f"{m}_mean"] = round(ss[m].mean(), 4)
                row[f"{m}_sd"]   = round(ss[m].std(),  4)
            rows.append(row)
    return pd.DataFrame(rows)

def print_table(agg_df):
    sep = "═"*118
    print(f"\n{sep}")
    print("  RESULTS — ISRG EVALUATION  "
          "| 1,452 records | 90 queries | "
          f"{agg_df['system'].nunique()} systems")
    print(sep)
    hdr = (f"  {'Tier':8} {'Code':5} {'System':38} {'N':>4}  "
           f"{'NDCG@10':>8}  {'MAP':>7}  {'MRR':>7}  "
           f"{'P@5':>7}  {'R@10':>7}  {'Succ@5':>7}  {'Zero%':>7}")
    print(hdr)
    prev = None
    for _, r in agg_df.iterrows():
        if r["tier"] != prev:
            if prev is not None: print("─"*118)
            prev = r["tier"]
        print(f"  {r['tier']:8} {r['system_code']:5} {r['system']:38} "
              f"{int(r['n_queries']):>4}  "
              f"{r['ndcg_at_10_mean']:>8.4f}  {r['map_mean']:>7.4f}  "
              f"{r['mrr_mean']:>7.4f}  {r['p_at_5_mean']:>7.4f}  "
              f"{r['recall_at_10_mean']:>7.4f}  "
              f"{r['success_at_5_mean']:>7.4f}  "
              f"{r['zero_result_mean']:>7.4f}")
    print(sep)

# ══════════════════════════════════════════════════════════════════════════════
# DUAL-EVALUATOR TERMINAL JUDGING
# ══════════════════════════════════════════════════════════════════════════════
SCALE = {"2":2,"r":2,"R":2,"1":1,"p":1,"P":1,"0":0,"n":0,"N":0}

def judge(ranked_lists, df):
    """
    Side-by-side terminal judging.
    Both evaluators see the same title; each judges independently.
    Scale: 2=Relevant  1=Partially Relevant  0=Non-Relevant
    Commands: s=skip title  d=done this query  q=quit & save
    """
    judgements = _load(JUDGED_JSON, {})

    print("\n" + "═"*80)
    print("  DUAL-EVALUATOR RELEVANCE JUDGING")
    print("  2 = Relevant    1 = Partially Relevant    0 = Non-Relevant")
    print("  Shortcuts: R=2  P=1  N=0  |  s=skip  d=done query  q=quit")
    print("═"*80)

    queries_todo = [
        (qid, tier, text) for qid, tier, text in QUERY_SET
        if any(
            judgements.get(qid, {}).get(t, {}).get("e1") is None or
            judgements.get(qid, {}).get(t, {}).get("e2") is None
            for sys in ranked_lists.get(qid, {}).values()
            for t in sys
        ) or qid not in judgements
    ]

    total = len(queries_todo)
    print(f"\n  {total} queries to judge  "
          f"({len(QUERY_SET)-total} already complete)\n")

    for qi, (qid, tier, text) in enumerate(queries_todo, 1):
        print(f"\n{'═'*80}")
        print(f"  [{qi}/{total}]  {qid}  ({tier.upper()})  \"{text}\"")
        print(f"{'─'*80}")

        # Collect unique titles across all systems for this query
        seen, all_titles = set(), []
        for sys_name in ALL_SYSTEMS:
            for t in ranked_lists.get(qid, {}).get(sys_name, []):
                tl = t.lower().strip()
                if tl not in seen and t != "[NO RESULTS]":
                    all_titles.append(t)
                    seen.add(tl)

        if not all_titles:
            print("  [No results from any system]\n")
            judgements.setdefault(qid, {})
            _save(JUDGED_JSON, judgements)
            continue

        # Show which systems retrieved results
        print(f"  Systems with results:")
        for sys_name in ALL_SYSTEMS:
            res = ranked_lists.get(qid, {}).get(sys_name, [])
            code = f"S{str(ALL_SYSTEMS.index(sys_name)+1).zfill(2)}"
            print(f"    {code}  {sys_name:40}  {len(res)} results")
        print(f"\n  {len(all_titles)} unique titles to judge\n")

        qj    = judgements.get(qid, {})
        e1_r, e2_r = [], []

        for ti, title in enumerate(all_titles, 1):
            existing = qj.get(title, {})
            if existing.get("e1") is not None and existing.get("e2") is not None:
                e1_r.append(existing["e1"])
                e2_r.append(existing["e2"])
                continue   # already judged

            # Show which systems rank this title and where
            appears = []
            for s in ALL_SYSTEMS:
                rl = ranked_lists.get(qid, {}).get(s, [])
                if title in rl:
                    appears.append(
                        f"S{str(ALL_SYSTEMS.index(s)+1).zfill(2)}@{rl.index(title)+1}"
                    )
            appears_str = "  ".join(appears[:6])

            # Metadata
            m = df[df["title"]==title]
            if not m.empty:
                r   = m.iloc[0]
                auth = str(r.get("author",""))[:45] or "—"
                yr   = str(r.get("pub_year",""))[:4]
                lang = str(r.get("language",""))
                subj = str(r.get("subjects",""))[:70]
            else:
                auth=yr=lang=subj=""

            print(f"  [{ti:3}] {title}")
            if auth: print(f"         {auth}  {yr}  [{lang}]")
            if subj: print(f"         Subjects: {subj}")
            print(f"         Ranked in: {appears_str}")

            # Evaluator 1
            e1 = None
            while e1 is None:
                inp = input("         Evaluator 1 (2/R · 1/P · 0/N · s · q): ").strip().lower()
                if inp == "q":
                    _save(JUDGED_JSON, judgements)
                    print("\n  Saved. Resume with --mode judge\n")
                    return judgements
                if inp == "s": break
                if inp in SCALE: e1 = SCALE[inp]
                else: print("         Invalid.")
            if inp == "s": continue

            # Evaluator 2
            e2 = None
            while e2 is None:
                inp = input("         Evaluator 2 (2/R · 1/P · 0/N · s · q): ").strip().lower()
                if inp == "q":
                    _save(JUDGED_JSON, judgements)
                    print("\n  Saved. Resume with --mode judge\n")
                    return judgements
                if inp == "s": break
                if inp in SCALE: e2 = SCALE[inp]
                else: print("         Invalid.")
            if inp == "s": continue

            existing["e1"] = e1
            existing["e2"] = e2
            qj[title]      = existing
            e1_r.append(e1)
            e2_r.append(e2)

        judgements[qid] = qj
        _save(JUDGED_JSON, judgements)

        # Live κ after each query
        if len(e1_r) >= 3 and len(e1_r) == len(e2_r):
            k, n = weighted_kappa(e1_r, e2_r)
            print(f"\n  κ ({qid}): {k:.3f}  {kappa_label(k)}  [{n} judgements]")

    # Global κ
    _compute_kappa(judgements)
    return judgements


def _compute_kappa(judgements):
    e1_all, e2_all = [], []
    tier_data = defaultdict(lambda: {"e1":[],"e2":[]})
    for qid, tier, _ in QUERY_SET:
        for title, scores in judgements.get(qid, {}).items():
            e1 = scores.get("e1")
            e2 = scores.get("e2")
            if e1 is not None and e2 is not None:
                e1_all.append(e1)
                e2_all.append(e2)
                tier_data[tier]["e1"].append(e1)
                tier_data[tier]["e2"].append(e2)

    if not e1_all: return

    k, n = weighted_kappa(e1_all, e2_all)
    result = {
        "overall_weighted_kappa": k,
        "n_judgements": n,
        "interpretation": kappa_label(k),
        "method": "Linear weighted Cohen's kappa (3-level ordinal)",
        "scale": "0=Non-Relevant  1=Partially Relevant  2=Relevant",
        "by_tier": {},
    }
    print(f"\n  ══ INTER-RATER AGREEMENT ══")
    print(f"  Overall κ = {k:.4f}  ({kappa_label(k)})  [{n} judgements]")
    for tier, d in tier_data.items():
        if len(d["e1"]) >= 3:
            tk, tn = weighted_kappa(d["e1"], d["e2"])
            result["by_tier"][tier] = {
                "kappa": tk, "n": tn, "interpretation": kappa_label(tk)
            }
            print(f"  {tier:10}: κ = {tk:.4f}  ({kappa_label(tk)})  [{tn}]")
    _save(KAPPA_JSON, result)
    print(f"  Saved: {KAPPA_JSON}")
    return result

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="ISRG Evaluation Pipeline")
    ap.add_argument("--mode", choices=["stub","judge","metrics"],
                    default="stub",
                    help="stub=retrieve only | judge=judge+retrieve | metrics=compute metrics")
    ap.add_argument("--corpus",        default="opac_mzu_master.csv")
    ap.add_argument("--topk",    type=int, default=10)
    ap.add_argument("--ollama",        default="llama2",
                    help="Ollama model name (default: llama2)")
    ap.add_argument("--no-llm",  action="store_true",
                    help="Skip LLM systems — run only S01-S06")
    ap.add_argument("--skip-retrieval", action="store_true",
                    help="Load ranked_lists.json instead of re-running retrieval")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    systems = [s for s in ALL_SYSTEMS
               if not (args.no_llm and s in LLM_SYSTEMS)]

    print(f"\n{'═'*70}")
    print(f"  ISRG EVALUATION  |  IPM-D-26-03777")
    print(f"  Mode     : {args.mode}")
    print(f"  Corpus   : {args.corpus}")
    print(f"  Queries  : {len(QUERY_SET)} "
          f"(T3={sum(1 for _,t,_ in QUERY_SET if t=='tier_3')} "
          f"T2={sum(1 for _,t,_ in QUERY_SET if t=='tier_2')} "
          f"T1={sum(1 for _,t,_ in QUERY_SET if t=='tier_1')})")
    print(f"  Systems  : {len(systems)}")
    print(f"  LLM model: {args.ollama}")
    print(f"  Top-K    : {args.topk}")
    print(f"{'═'*70}\n")

    # ── Load corpus ───────────────────────────────────────────────────────────
    print("[1] Loading corpus...")
    df = load_corpus(args.corpus)

    # ── Load or run retrieval ─────────────────────────────────────────────────
    if args.skip_retrieval and RANKED_JSON.exists():
        print("\n[2] Loading saved ranked lists...")
        ranked_lists = _load(RANKED_JSON)
        print(f"  Loaded {len(ranked_lists)} queries from {RANKED_JSON}")
    else:
        print("\n[2] Loading models...")
        df, models = load_backend(
            corpus_files=(args.corpus, "opac_mzu_master.csv", "opac_demo.csv"),
            cache_mizbert="embs_mizbert_solo.npy",   # exact same as app.py
            cache_bgem3="embs_bgem3.npy",            # exact same as app.py
        )
        print(f"\n[3] Running retrieval  "
              f"({len(QUERY_SET)} queries × {len(systems)} systems)...")
        ranked_lists = {}
        for qi, (qid, tier, text) in enumerate(QUERY_SET, 1):
            lang_info = detect_language(text)
            ranked_lists[qid] = {}
            for sys_name in systems:
                ranked_lists[qid][sys_name] = retrieve(
                    sys_name, text, lang_info, df,
                    models, args.topk, args.ollama,
                )
            if qi % 10 == 0 or qi == len(QUERY_SET):
                print(f"  {qi}/{len(QUERY_SET)} queries done")

        _save(RANKED_JSON, ranked_lists)
        print(f"  Ranked lists saved: {RANKED_JSON}")

    # Save ranked CSV always
    print("\n[4] Saving ranked lists CSV...")
    save_ranked_csv(ranked_lists, df, systems)

    if args.mode == "stub":
        # Quick zero-result summary
        print("\n  Zero-result summary:")
        for s in systems[:6]:
            z = sum(1 for qid,_,_ in QUERY_SET
                    if not ranked_lists.get(qid,{}).get(s,[]))
            t3 = sum(1 for qid,t,_ in QUERY_SET
                     if t=="tier_3" and not ranked_lists.get(qid,{}).get(s,[]))
            print(f"    {s:38}: {z:2}/90 zero  (T3={t3}/30)")
        print(f"\n  Next: python evaluate_IPM_.py --mode judge")
        return

    # ── Judging ───────────────────────────────────────────────────────────────
    if args.mode in ("judge", "metrics"):
        if args.mode == "judge":
            print("\n[5] Starting dual-evaluator judging...")
            judgements = judge(ranked_lists, df)
        else:
            print("\n[5] Loading saved judgements...")
            judgements = _load(JUDGED_JSON)
            if not judgements:
                sys.exit(f"  No judgements at {JUDGED_JSON}. "
                         f"Run --mode judge first.")
            print(f"  Loaded judgements for {len(judgements)} queries")
            _compute_kappa(judgements)

    # ── Metrics ───────────────────────────────────────────────────────────────
    print("\n[6] Computing metrics...")

    def pooled(qid):
        """Average e1+e2, rounded to 0/1/2."""
        pool = {}
        for title, s in judgements.get(qid, {}).items():
            e1, e2 = s.get("e1"), s.get("e2")
            if   e1 is not None and e2 is not None:
                pool[title] = round((e1+e2)/2)
            elif e1 is not None: pool[title] = e1
            elif e2 is not None: pool[title] = e2
        return pool

    rows = []
    for qid, tier, text in QUERY_SET:
        pool = pooled(qid)
        if not pool: continue
        for sys_name in systems:
            retrieved = ranked_lists.get(qid, {}).get(sys_name, [])
            m = compute_metrics(retrieved, pool)
            code = f"S{str(ALL_SYSTEMS.index(sys_name)+1).zfill(2)}"
            rows.append({
                "query_id":qid, "tier":tier, "query_text":text,
                "system":sys_name, "system_code":code,
                "n_retrieved_titles": " | ".join(retrieved),
                **m,
            })

    per_query_df = pd.DataFrame(rows)
    per_query_df.to_csv(METRICS_CSV, index=False)
    print(f"  Per-query metrics: {METRICS_CSV}  ({len(per_query_df)} rows)")

    agg_df = aggregate(per_query_df, systems)
    agg_df.to_csv(AGG_CSV, index=False)
    print(f"  Aggregated metrics: {AGG_CSV}")

    print("  Running statistical tests...")
    stat_df = run_stats(per_query_df)
    stat_df.to_csv(STATS_CSV, index=False)
    print(f"  Statistical tests: {STATS_CSV}  ({len(stat_df)} comparisons)")

    print_table(agg_df)

    print(f"\n  OUTPUT FILES:")
    for f in [RANKED_CSV, METRICS_CSV, AGG_CSV, STATS_CSV, KAPPA_JSON]:
        if Path(f).exists():
            print(f"  {f}")
    print()

if __name__ == "__main__":
    main()
