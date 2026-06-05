"""
retrieval_core.py
=================
Shared retrieval engine for:
  - app.py          (Streamlit OPAC interface)
  - evaluate_IPM_.py (Cranfield evaluation pipeline)

Retrieval systems (S1–S14)
--------------------------
S01  Keyword                     lexical baseline
S02  BM25                        probabilistic baseline
S03  MizBERT                     domain-specific semantic
S04  BGE-M3                      SOTA multilingual dense
S05  MizBERT + CGVB              domain + cultural expansion
S06  BGE-M3  + CGVB              SOTA  + cultural expansion
S07  MizBERT + LLM-QE            domain + LLM query expansion
S08  BGE-M3  + LLM-QE            SOTA  + LLM query expansion
S09  MizBERT + LLM-RR            domain + LLM reranking
S10  BGE-M3  + LLM-RR            SOTA  + LLM reranking
S11  MizBERT + CGVB + LLM-RR    domain + cultural + reranking
S12  BGE-M3  + CGVB + LLM-RR    SOTA  + cultural + reranking
S13  MizBERT + CGVB + LLM-QE + LLM-RR   full hybrid (MizBERT)
S14  BGE-M3  + CGVB + LLM-QE + LLM-RR   full hybrid (BGE-M3)

Usage
-----
from retrieval_core import load_backend, run_system, ALL_SYSTEMS, detect_language

df, models = load_backend()
lang_info  = detect_language("mizo religion")
results    = run_system("BGE-M3 + CGVB", "mizo religion", lang_info, df, models, top_k=5)
"""

import os
import re
import json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

ALL_SYSTEMS = [
    # Lexical baselines
    "Keyword",
    "BM25",
    # Pure semantic
    "MizBERT",
    "BGE-M3",
    # + CGVB cultural expansion
    "MizBERT + CGVB",
    "BGE-M3 + CGVB",
    # + LLM query expansion
    "MizBERT + LLM-QE",
    "BGE-M3 + LLM-QE",
    # + LLM reranking
    "MizBERT + LLM-RR",
    "BGE-M3 + LLM-RR",
    # + CGVB + LLM reranking
    "MizBERT + CGVB + LLM-RR",
    "BGE-M3 + CGVB + LLM-RR",
    # Full hybrids (QE → dense → CGVB → RR)
    "MizBERT + CGVB + LLM-QE + LLM-RR",
    "BGE-M3 + CGVB + LLM-QE + LLM-RR",
]

SYSTEM_CODES = {s: f"S{str(i+1).zfill(2)}" for i, s in enumerate(ALL_SYSTEMS)}

# ══════════════════════════════════════════════════════════════════════════════
# CGVB SKOS ONTOLOGY
# (dictionary-validated, 78 concepts — Lorrain 1898/1940 + JF Laldailova + Glosbe)
# ══════════════════════════════════════════════════════════════════════════════

MIZO_WORDS = {
    'sakhua','tlawmngaihna','kohhran','pathian','biak','hnam','zirna',
    'chanchin','kristian','thlarau','lungawi','tlangval','inpawl',
    'zalenna','rawng','bawltu','chhung','thlirna','chawimawina',
    'hnatlangpawl','kawlni','leilung','mipui','ramri','siamtu',
    'leh','chu','kan','nih','zawk','pawh','tur','tih','lo',
    'hian','duh','theih','thleng','a','mi','van','ram','vawk',
    'hringnun','khawvel','nghilh','beiseina','hmangaihna','chuailo',
    'thukhawchang','tawng','zotawng','lungrualna','nukawki','hnehna',
    'buaina','khawtlang','nula','thinlung','ramloh','kuhmum','naupang',
    'zanlai','chawlhna','hlimna','daidanna','keimah','khuanu','nunhlui',
    'thimhmul','mangtha','thla','lairam','krista','chantual','zonun',
    'lungang','mizote','isua','thangzawra','thawnthu','hlahril',
    'pialral','nunna','pasaltha','khuangchera','hmangaih','lehkhabu',
    'zofate',
}

MIZO_CONTEXT = {
    'mizo','mizoram','lushai','aizawl','chakma','bru',
    'reang','hmar','zomi','sakhua','tlawmngaihna','pathian',
    'zo','zofate','mizote',
}

UNICODE_BLOCKS = [
    (0x0900, 0x097F, "Hindi",     "Devanagari",  "IN"),
    (0x0980, 0x09FF, "Bengali",   "Bengali",     "IN"),
    (0x0A00, 0x0A7F, "Punjabi",   "Gurmukhi",    "IN"),
    (0x0A80, 0x0AFF, "Gujarati",  "Gujarati",    "IN"),
    (0x0B00, 0x0B7F, "Odia",      "Odia",        "IN"),
    (0x0B80, 0x0BFF, "Tamil",     "Tamil",       "IN"),
    (0x0C00, 0x0C7F, "Telugu",    "Telugu",      "IN"),
    (0x0C80, 0x0CFF, "Kannada",   "Kannada",     "IN"),
    (0x0D00, 0x0D7F, "Malayalam", "Malayalam",   "IN"),
    (0x0600, 0x06FF, "Urdu",      "Arabic",      "IN"),
    (0xABC0, 0xABFF, "Manipuri",  "Meitei Mayek","IN"),
]

MIZO_SYNONYMS = {
    "tlawmngaihna":  ["self-sacrifice","altruism","selflessness",
                      "communal responsibility","ethics","solidarity",
                      "mutual aid","social obligation"],
    "sakhua":        ["indigenous religion","belief system","tribal religion",
                      "mizo religion","ethnic faith","animism",
                      "mizo worldview","pathian","kohhran"],
    "kohhran":       ["church","christian congregation","presbyterian church",
                      "religious institution","mizo church","denomination",
                      "fellowship","community organisation"],
    "pathian":       ["God","divine being","supreme being","deity","spirituality"],
    "hnam":          ["ethnic group","tribe","nation","people",
                      "indigenous people","mizo identity","community","mizo ethnic"],
    "chawimawina":   ["honour","glory","social respect","prestige",
                      "recognition","dignity","social esteem"],
    "zalenna":       ["freedom","liberty","autonomy","independence",
                      "self-determination","emancipation"],
    "inpawl":        ["assembly","fellowship","social association",
                      "community organisation","communal participation","collective"],
    "hnatlangpawl":  ["community cooperation","collective work",
                      "communal labour","mutual aid","volunteerism","community service"],
    "kristian":      ["christianity","christian","christian faith",
                      "evangelical","protestantism"],
    "thlarau":       ["spirit","soul","spiritual essence","ghost",
                      "inner being","mizo spirituality"],
    "pialral":       ["heaven","paradise","afterlife","eternal life",
                      "mizo eschatology","salvation"],
    "biak":          ["worship","prayer","reverence","devotion",
                      "religious practice","ritual"],
    "mipui":         ["people","public","community","citizens","masses","society"],
    "zirna":         ["education","learning","study","knowledge","scholarship","literacy"],
    "zofate":        ["mizo people","zo people","indigenous community",
                      "mizo identity","tribal people"],
    "mizote":        ["mizo people","mizo community","mizo tribe","indigenous mizo"],
    "chhung":        ["family","household","kinship","domestic","home"],
    "khawtlang":     ["society","community","neighbourhood",
                      "social environment","village community"],
    "khawvel":       ["world","earth","human existence","worldview","life"],
    "hringnun":      ["biography","life story","life journey",
                      "personal narrative","memoir","way of life"],
    "naupang":       ["children","child","juvenile","young people"],
    "krista":        ["Christ","Jesus Christ","messiah","saviour"],
    "isua":          ["Jesus","Jesus Christ","Lord","saviour"],
    "buaina":        ["conflict","war","trouble","crisis","insurgency","ethnic conflict"],
    "thukhawchang":  ["testimony","witness","declaration","faith narrative","mizo testimony"],
    "beiseina":      ["hope","expectation","trust","aspiration","faith"],
    "tawng":         ["language","speech","tongue","dialect","communication"],
    "zotawng":       ["mizo language","lushai language","indigenous language","zo language"],
    "lairam":        ["plains","lowlands","india","mainland india"],
    "ramri":         ["homeland","mizoram","territory","ancestral land","beautiful land"],
    "zonun":         ["homeland","mizoram","zo homeland","territory"],
    "nunna":         ["life","existence","biography","human experience","living"],
    "lungawi":       ["contentment","peace","happiness","satisfaction",
                      "wellbeing","spiritual peace"],
    "khuanu":        ["mother","maternal","nurturing","parenthood"],
    "nunhlui":       ["history","past","heritage","memoir","ancestral history"],
    "pasaltha":      ["hero","warrior","folk hero","legend","mizo hero","valiant man"],
    "khuangchera":   ["folk hero","legendary figure","mizo legend","warrior","national hero"],
    "thangzawra":    ["folk hero","literary character","mizo hero","legend"],
    "thlirna":       ["perspective","viewpoint","reflection","vision","critical view"],
    "hmangaih":      ["love","affection","devotion","romance","attachment"],
    "hmangaihna":    ["love","loving kindness","affection","devotion",
                      "compassion","charity"],
    "chantual":      ["morning","dawn","new beginning","sunrise"],
    "lehkhabu":      ["book","written work","text","publication","scripture"],
    "thinlung":      ["heart","conscience","inner feeling","emotion","soul"],
    "lungrualna":    ["sorrow","sadness","grief","heartache","lamentation","distress"],
    "chanchin":      ["news","history","information","account",
                      "narrative","chronicle","matter"],
    "thawnthu":      ["fiction","narrative","short story","prose fiction",
                      "folk tale","story"],
    "hlahril":       ["poetry","poem","verse","lyric","mizo poetry"],
    "nghilh":        ["forgetting","forgetfulness","oblivion"],
    "chuailo":       ["helplessness","destitution","vulnerability","isolation","poverty"],
    "nukawki":       ["longing","nostalgia","yearning","homesickness","desire"],
    "hnehna":        ["victory","triumph","overcoming","success","conquest"],
    "nula":          ["girl","maiden","young woman","female youth"],
    "ramloh":        ["wilderness","uninhabited land","frontier","forest","remote area"],
    "kuhmum":        ["cloud","mist","fog","obscurity"],
    "zanlai":        ["night","evening","darkness","night-time"],
    "chawlhna":      ["sanctuary","resting place","refuge","haven"],
    "hlimna":        ["happiness","joy","gladness","delight","wellbeing"],
    "daidanna":      ["surprise","wonder","astonishment","awe"],
    "keimah":        ["self","identity","myself","personal identity","autobiography"],
    "thimhmul":      ["darkness","shadow","obscurity","gloom"],
    "mangtha":       ["loss","bereavement","grief","deprivation"],
    "thla":          ["moon","month","lunar","moonlight"],
    # Phrase-level CGVB mappings
    "mizo religion":    ["mizo sakhua","sakhua","pathian","mizo faith",
                         "mizo belief","kohhran","biak","kristian mizo",
                         "indigenous religion mizoram"],
    "mizo belief":      ["mizo sakhua","sakhua","pathian","thlarau","mizo faith","belief system"],
    "mizo culture":     ["mizo sakhua","sakhua","tlawmngaihna","mizo tradition",
                         "mizo custom","hnam","mizo way of life","mizo society"],
    "mizo tradition":   ["tlawmngaihna","sakhua","mizo custom","mizo ethics",
                         "mizo values","chawimawina","customary law mizoram"],
    "mizo society":     ["hnam","mipui","hnatlangpawl","mizo community",
                         "mizo social","inpawl","khawtlang"],
    "mizo history":     ["mizo chanchin","lushai hills","mizoram history","mizo past","nunhlui"],
    "mizo literature":  ["mizo ziak","mizo chanchinbu","mizo poem",
                         "mizo writing","thawnthu","hlahril"],
    "mizo music":       ["mizo hla","mizo song","mizo dance","cheraw","mizo traditional songs"],
    "mizo people":      ["lushai","mizo tribe","mizo community","hnam",
                         "mizo ethnic","zofate","mizote"],
    "mizo ethics":      ["tlawmngaihna","mizo values","mizo moral",
                         "mizo selflessness","self-sacrifice","altruism"],
    "mizo church":      ["kohhran","mizo christianity","presbyterian mizoram",
                         "christian congregation"],
    "mizo christianity":["kohhran","kristian","mizo church",
                         "mission mizoram","evangelical revival mizoram"],
    "mizo language":    ["lushai language","mizo dialect","mizo linguistics","zotawng","tawng"],
    "mizoram":          ["mizo","lushai hills","northeast india mizo","ramri","zonun"],
    "northeast india":  ["mizoram","mizo","lushai","hmar","zomi","chakma","lairam"],
    "indigenous":       ["mizo","tribal mizoram","sakhua","tlawmngaihna","indigenous people"],
    "tribal":           ["mizo tribe","mizo traditional","mizoram tribal","hmar","hnam"],
    "community":        ["mipui","inpawl","hnatlangpawl","mizo society","khawtlang"],
    "solidarity":       ["tlawmngaihna","mizo community","inpawl","self-sacrifice","altruism"],
    "freedom":          ["zalenna","mizo independence","mizoram freedom","liberty","autonomy"],
    "library":          ["pustakalaya","granthagar","library development","opac","zirna"],
    "religion":         ["mizo sakhua","sakhua","pathian","kohhran","biak",
                         "tribal religion","christianity mizoram","indigenous religion"],
    "belief":           ["sakhua","pathian","mizo belief","thlarau","beiseina"],
    "love":             ["hmangaihna","hmangaih","loving kindness"],
    "hope":             ["beiseina","trust","expectation"],
    "education":        ["zirna","learning","study","scholarship"],
    "biography":        ["hringnun","life story","personal narrative"],
    "hero":             ["pasaltha","khuangchera","thangzawra","folk hero","legend"],
    "heaven":           ["pialral","paradise","eternal life"],
    "conflict":         ["buaina","insurgency","war","ethnic conflict"],
    "spirit":           ["thlarau","soul","spiritual essence"],
    "honour":           ["chawimawina","social respect","prestige","dignity"],
    "family":           ["chhung","household","kinship"],
    "children":         ["naupang","child","juvenile","young people"],
    "poetry":           ["hlahril","poem","verse","mizo poetry"],
    "fiction":          ["thawnthu","narrative","short story","folk tale"],
    "marriage":         ["mizo inneih","mizo marriage","customary law","mizo hnam dan"],
    "customary law":    ["mizo hnam dan","mizo custom","tradition","inneih"],
    "history":          ["chanchin","nunhlui","mizo chanchin","chronicle","account"],
    "cooperation":      ["hnatlangpawl","tlawmngaihna","inpawl","mutual aid"],
    "identity":         ["hnam","keimah","mizo identity","ethnic group"],
}

WORD_TO_SYNONYMS = {
    "religion": "religion", "sakhua": "sakhua", "belief": "belief",
    "culture": "mizo culture", "tradition": "mizo tradition",
    "society": "mizo society", "history": "mizo history",
    "literature": "mizo literature", "music": "mizo music",
    "people": "mizo people", "ethics": "mizo ethics",
    "church": "mizo church", "christianity": "mizo christianity",
    "language": "mizo language", "indigenous": "indigenous",
    "tribal": "tribal", "community": "community",
    "solidarity": "solidarity", "freedom": "freedom", "library": "library",
    "love": "love", "hope": "hope", "education": "education",
    "biography": "biography", "hero": "hero", "heaven": "heaven",
    "conflict": "conflict", "spirit": "spirit", "honour": "honour",
    "family": "family", "children": "children", "poetry": "poetry",
    "fiction": "fiction", "marriage": "marriage", "cooperation": "cooperation",
    "identity": "identity", "history": "history",
    # Direct Mizo word routing
    "tlawmngaihna": "tlawmngaihna", "kohhran": "kohhran",
    "pathian": "pathian", "hnam": "hnam", "zalenna": "zalenna",
    "inpawl": "inpawl", "thlarau": "thlarau", "pialral": "pialral",
    "chanchin": "chanchin", "zirna": "zirna", "lungawi": "lungawi",
    "tawng": "tawng", "zotawng": "zotawng", "hringnun": "hringnun",
    "naupang": "naupang", "buaina": "buaina", "beiseina": "beiseina",
    "hmangaihna": "hmangaihna", "hmangaih": "hmangaih",
    "khawvel": "khawvel", "thawnthu": "thawnthu", "hlahril": "hlahril",
    "pasaltha": "pasaltha", "khuangchera": "khuangchera",
    "lungrualna": "lungrualna", "zofate": "zofate", "mizote": "mizote",
    "chhung": "chhung", "mipui": "mipui", "nunna": "nunna",
    "thlirna": "thlirna", "chawimawina": "chawimawina",
    "hnatlangpawl": "hnatlangpawl", "biak": "biak", "kristian": "kristian",
    "khawtlang": "khawtlang", "nunhlui": "nunhlui",
    "thangzawra": "thangzawra", "keimah": "keimah",
}

COMMON = {
    'the','a','an','in','of','and','or','for','to','with',
    'is','are','was','were','be','by','from','at','this',
    'that','it','on','as','not','but','all','about','up',
    'if','into','over','after','me','my','we','our',
}

# ══════════════════════════════════════════════════════════════════════════════
# LANGUAGE DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def detect_language(text: str) -> dict:
    words = set(re.findall(r"[a-zA-Z']+", text.lower()))
    counts, total = {}, 0
    for ch in text:
        if ch in (' ', '\n', '\t'):
            continue
        total += 1
        cp = ord(ch)
        for lo, hi, lang, script, flag in UNICODE_BLOCKS:
            if lo <= cp <= hi:
                key = (lang, script, flag)
                counts[key] = counts.get(key, 0) + 1
                break
    if counts and total > 0:
        best = max(counts, key=counts.get)
        lang, script, flag = best
        return {"name": lang, "script": script, "flag": flag,
                "route": "indic", "confidence": int((counts[best] / total) * 100)}
    mizo_hits = words & (MIZO_WORDS - COMMON)
    if mizo_hits:
        return {"name": "Mizo (Lushai)", "script": "Romanised Mizo",
                "flag": "IN", "route": "mizo",
                "confidence": min(100, len(mizo_hits) * 35)}
    if words & MIZO_CONTEXT:
        return {"name": "English (Mizo context)", "script": "Latin",
                "flag": "GB", "route": "mizo_context", "confidence": 90}
    return {"name": "English", "script": "Latin",
            "flag": "GB", "route": "english", "confidence": 100}

# ══════════════════════════════════════════════════════════════════════════════
# CGVB EXPANSION
# ══════════════════════════════════════════════════════════════════════════════

def get_cgvb_variants(query: str, lang_info: dict) -> list:
    """CGVB-SKOS expansion — returns [query] + culturally grounded variants."""
    if lang_info["route"] not in ("mizo", "mizo_context", "english"):
        return [query]
    q_lower = query.lower().strip()
    variants = [query]
    for key, synonyms in MIZO_SYNONYMS.items():
        if key in q_lower:
            for s in synonyms:
                if s not in variants:
                    variants.append(s)
    for word, syn_key in WORD_TO_SYNONYMS.items():
        if word in set(q_lower.split()) and syn_key in MIZO_SYNONYMS:
            for s in MIZO_SYNONYMS[syn_key]:
                if s not in variants:
                    variants.append(s)
    return variants

# ══════════════════════════════════════════════════════════════════════════════
# LLM QUERY EXPANSION  (Ollama)
# ══════════════════════════════════════════════════════════════════════════════

LLM_QE_PROMPT = """\
You are assisting with an Indigenous library catalogue search at Mizoram University, India.
The catalogue contains books about Mizo language, culture, history, religion, and society.

Expand the following search query with 3 to 5 semantically related terms or short phrases
that would help retrieve relevant Mizo library records.
Return ONLY a JSON array of strings. No explanation. No markdown.
Example: ["term1","term2","term3"]

Query: {query}"""

def llm_expand_query(query: str, model: str = "llama2",
                     ollama_url: str = "http://localhost:11434") -> list:
    """
    Expand query using local Ollama.
    Returns [query] + LLM-generated expansions.
    Falls back to [query] on any error (Ollama not running, timeout, etc.)
    """
    try:
        import urllib.request
        payload = json.dumps({
            "model": model,
            "prompt": LLM_QE_PROMPT.format(query=query),
            "stream": False,
            "options": {"temperature": 0.2},
        }).encode()
        req = urllib.request.Request(
            f"{ollama_url}/api/generate",
            data=payload, method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = json.loads(resp.read())["response"].strip()
        raw = re.sub(r"```json|```", "", raw).strip()
        expansions = json.loads(raw)
        if isinstance(expansions, list):
            return [query] + [e for e in expansions
                               if isinstance(e, str) and e != query]
    except Exception:
        pass
    return [query]

# ══════════════════════════════════════════════════════════════════════════════
# LLM RERANKER  (Ollama)
# ══════════════════════════════════════════════════════════════════════════════

LLM_RR_PROMPT = """\
You are a library relevance expert for Mizoram University Library.
Given the search query and a list of book titles with their index numbers,
rank the titles from most relevant to least relevant.
Return ONLY a JSON array of the index numbers in order of relevance.
Example for 5 results: [2,0,4,1,3]

Query: {query}

Titles:
{titles}"""

def llm_rerank(query: str, titles: list, model: str = "llama2",
               ollama_url: str = "http://localhost:11434") -> list:
    """
    Rerank a list of titles using local Ollama.
    Returns reordered titles. Falls back to original order on error.
    """
    if not titles:
        return titles
    try:
        import urllib.request
        titles_str = "\n".join(f"[{i}] {t}" for i, t in enumerate(titles))
        payload = json.dumps({
            "model": model,
            "prompt": LLM_RR_PROMPT.format(query=query, titles=titles_str),
            "stream": False,
            "options": {"temperature": 0.0},
        }).encode()
        req = urllib.request.Request(
            f"{ollama_url}/api/generate",
            data=payload, method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = json.loads(resp.read())["response"].strip()
        raw = re.sub(r"```json|```", "", raw).strip()
        order = json.loads(raw)
        if isinstance(order, list) and all(isinstance(i, int) for i in order):
            reranked = [titles[i] for i in order if 0 <= i < len(titles)]
            for t in titles:
                if t not in reranked:
                    reranked.append(t)
            return reranked
    except Exception:
        pass
    return titles

# ══════════════════════════════════════════════════════════════════════════════
# BACKEND LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_backend(
    corpus_files=("opac_mzu_master.csv", "opac_demo.csv"),
    cache_mizbert="embs_mizbert.npy",
    cache_bgem3="embs_bgem3.npy",
):
    """
    Load corpus, build BM25 index, load MizBERT and BGE-M3, encode corpus.

    Returns
    -------
    df     : pd.DataFrame  — bibliographic corpus
    models : dict          — keys: "mizbert", "bgem3", "bm25",
                             "embs_mizbert", "embs_bgem3"
    """
    from sentence_transformers import SentenceTransformer, models as st_models

    # ── Corpus ────────────────────────────────────────────────────────────────
    df = None
    for fname in corpus_files:
        if os.path.exists(fname):
            df = pd.read_csv(fname)
            print(f"  Corpus loaded: {fname} ({len(df)} records)")
            break
    if df is None:
        raise FileNotFoundError(
            f"No corpus file found. Tried: {corpus_files}"
        )
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    for col in ["title", "author", "subjects", "notes_contents", "language"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("")
    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)

    # Lexical systems (Keyword, BM25) use title + subjects + author only.
    # Semantic systems use title + subjects + author + notes —
    # notes contain rich Mizo-language content that activates MizBERT domain knowledge.
    df["lexical_text"] = (
        df["title"] + " " +
        df["subjects"] + " " +
        df["author"]
    )
    df["semantic_text"] = (
        df["title"] + " " +
        df["subjects"] + " " +
        df["notes_contents"] + " " +
        df["author"]
    )

    # ── MizBERT ───────────────────────────────────────────────────────────────
    print("  Loading MizBERT (robzchhangte/MizBERT)...")
    word_model = st_models.Transformer("robzchhangte/MizBERT")
    pool_model = st_models.Pooling(
        word_model.get_word_embedding_dimension(),
        pooling_mode_mean_tokens=True,
    )
    mizbert = SentenceTransformer(modules=[word_model, pool_model])

    if os.path.exists(cache_mizbert) and np.load(cache_mizbert).shape[0] == len(df):
        embs_miz = np.load(cache_mizbert)
        print(f"  MizBERT embeddings loaded from cache ({cache_mizbert})")
    else:
        print("  Encoding corpus with MizBERT...")
        embs_miz = mizbert.encode(
            df["semantic_text"].tolist(),
            show_progress_bar=True, batch_size=16,
        )
        np.save(cache_mizbert, embs_miz)
        print(f"  MizBERT embeddings saved to {cache_mizbert}")

    # ── BGE-M3 (SOTA) ─────────────────────────────────────────────────────────
    print("  Loading BGE-M3 (BAAI/bge-m3)...")
    bgem3 = SentenceTransformer("BAAI/bge-m3")

    if os.path.exists(cache_bgem3) and np.load(cache_bgem3).shape[0] == len(df):
        embs_bge = np.load(cache_bgem3)
        print(f"  BGE-M3 embeddings loaded from cache ({cache_bgem3})")
    else:
        print("  Encoding corpus with BGE-M3 (slower — SOTA model)...")
        passages = ["passage: " + t for t in df["semantic_text"].tolist()]
        embs_bge = bgem3.encode(
            passages, show_progress_bar=True, batch_size=8,
            normalize_embeddings=True,
        )
        np.save(cache_bgem3, embs_bge)
        print(f"  BGE-M3 embeddings saved to {cache_bgem3}")

    # ── BM25 ──────────────────────────────────────────────────────────────────
    # BM25 indexes on same field as all other systems — title + subjects + author.
    print("  Building BM25 index...")
    tokenized = [
        re.findall(r"[a-zA-Z']+", t.lower())
        for t in df["semantic_text"].tolist()
    ]
    bm25 = BM25Okapi(tokenized)

    models = {
        "mizbert":      mizbert,
        "bgem3":        bgem3,
        "bm25":         bm25,
        "embs_mizbert": embs_miz,
        "embs_bgem3":   embs_bge,
    }
    print(f"  Backend ready. {len(df)} records, 2 dense models, BM25.")
    return df, models

# ══════════════════════════════════════════════════════════════════════════════
# RETRIEVAL PRIMITIVES
# ══════════════════════════════════════════════════════════════════════════════

def keyword_search(query: str, df: pd.DataFrame, top_k: int = 5) -> list:
    """
    Lexical baseline — whole-word overlap on title + subjects.
    Stopwords filtered to prevent spurious matches on common words
    like 'and', 'the', 'of' and Mizo conjunction 'leh'.
    """
    _STOPWORDS = {
        'the','a','an','in','of','and','or','for','to','with',
        'is','are','was','were','be','by','from','at','this',
        'that','it','on','as','not','but','all','about','up',
        'if','into','over','after','me','my','we','our','its',
        'their','has','have','had','do','does','did','will',
        'would','could','should','may','might','shall','can',
        'than','then','so','yet','both','each','few','more',
        'most','other','some','such','no','nor','only','own',
        'same','too','very','just','leh',
    }
    terms = [
        t.strip() for t in query.lower().split()
        if len(t.strip()) > 1 and t.strip() not in _STOPWORDS
    ]
    if not terms:
        return []
    lex = (df["title"].str.lower() + " " + df["subjects"].str.lower())
    scores = lex.apply(
        lambda text: sum(
            bool(re.search(r'\b' + re.escape(t) + r'\b', text))
            for t in terms
        )
    )
    matched = df[scores > 0].copy()
    if matched.empty:
        return []
    matched["_score"] = scores[scores > 0]
    return list(matched.sort_values("_score", ascending=False).head(top_k)["title"])


def bm25_search(query: str, df: pd.DataFrame, bm25_index,
                top_k: int = 5) -> list:
    """BM25 probabilistic retrieval."""
    _BM25_STOP = {
        'the','a','an','in','of','and','or','for','to','with','is','are',
        'was','were','be','by','from','at','this','that','it','on','as',
        'not','but','all','about','up','if','into','over','after','me',
        'my','we','our','its','their','has','have','had','do','does','did',
        'will','would','could','should','may','might','shall','can','than',
        'then','so','yet','both','each','few','more','most','other','some',
        'such','no','nor','only','own','same','too','very','just','leh',
    }
    tokens = [t for t in re.findall(r"[a-zA-Z']+", query.lower())
              if t not in _BM25_STOP]
    if not tokens:
        return []
    scores = bm25_index.get_scores(tokens)
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [df.iloc[i]["title"] for i in top_idx if scores[i] > 0][:top_k]


def _mizo_boost(scores: np.ndarray, query: str, df: pd.DataFrame,
                lang_info: dict) -> np.ndarray:
    """
    Small metadata-aware boost for Mizo-routed queries.
    Keeps score differences meaningful without overwhelming semantic similarity.
    """
    if lang_info["route"] not in ("mizo", "mizo_context"):
        return scores
    scores = scores + (
        df["language"].str.lower().str.strip() == "mizo"
    ).values * 0.03
    mizo_title_pat = (
        r"sakhua|tlawmngaihna|kohhran|pathian|lushai|chanchin|hnam"
        r"|zalenna|chawimawina|kristian|thlarau|inpawl|hnatlangpawl"
    )
    scores = scores + df["title"].str.lower().str.contains(
        mizo_title_pat, regex=True, na=False
    ).values * 0.04
    return scores


def dense_retrieve(variants: list, embedder, corpus_embs: np.ndarray,
                   df: pd.DataFrame, lang_info: dict,
                   use_query_prefix: bool = False,
                   top_k: int = 5) -> list:
    """
    Dense retrieval with max-pooling over query variants.
    use_query_prefix=True adds 'query: ' prefix (required for BGE-M3).
    """
    all_scores = []
    for v in variants:
        text = f"query: {v}" if use_query_prefix else v
        q_emb = embedder.encode([text], normalize_embeddings=use_query_prefix)
        sim = cosine_similarity(q_emb, corpus_embs)[0]
        all_scores.append(sim)
    scores = np.max(all_scores, axis=0)
    scores = _mizo_boost(scores, variants[0], df, lang_info)
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [df.iloc[i]["title"] for i in top_idx]

# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM DISPATCHER
# ══════════════════════════════════════════════════════════════════════════════

def run_system(
    name: str,
    query: str,
    lang_info: dict,
    df: pd.DataFrame,
    models: dict,
    top_k: int = 5,
    ollama_model: str = "llama2",
    ollama_url: str = "http://localhost:11434",
) -> list:
    """
    Dispatch to one of the 14 retrieval systems.

    Parameters
    ----------
    name         : system name from ALL_SYSTEMS
    query        : raw user query string
    lang_info    : output of detect_language(query)
    df           : corpus DataFrame
    models       : dict from load_backend()
    top_k        : number of results
    ollama_model : Ollama model tag (default 'llama2')
    ollama_url   : Ollama server URL

    Returns
    -------
    list of title strings (up to top_k)
    """
    miz    = models["mizbert"]
    bge    = models["bgem3"]
    bm25   = models["bm25"]
    e_miz  = models["embs_mizbert"]
    e_bge  = models["embs_bgem3"]

    # ── Lazy expansion helpers ────────────────────────────────────────────────
    def cgvb():
        return get_cgvb_variants(query, lang_info)

    def llm_qe():
        return llm_expand_query(query, model=ollama_model, ollama_url=ollama_url)

    def cgvb_and_llm_qe():
        c = cgvb()
        l = llm_qe()
        return list(dict.fromkeys(c + l))  # deduplicate preserving order

    def rr(titles):
        return llm_rerank(query, titles, model=ollama_model, ollama_url=ollama_url)

    # ── S01 Keyword ───────────────────────────────────────────────────────────
    if name == "Keyword":
        return keyword_search(query, df, top_k)

    # ── S02 BM25 ──────────────────────────────────────────────────────────────
    elif name == "BM25":
        return bm25_search(query, df, bm25, top_k)

    # ── S03 MizBERT ───────────────────────────────────────────────────────────
    elif name == "MizBERT":
        return dense_retrieve([query], miz, e_miz, df, lang_info,
                               use_query_prefix=False, top_k=top_k)

    # ── S04 BGE-M3 ────────────────────────────────────────────────────────────
    elif name == "BGE-M3":
        return dense_retrieve([query], bge, e_bge, df, lang_info,
                               use_query_prefix=True, top_k=top_k)

    # ── S05 MizBERT + CGVB ────────────────────────────────────────────────────
    elif name == "MizBERT + CGVB":
        return dense_retrieve(cgvb(), miz, e_miz, df, lang_info,
                               use_query_prefix=False, top_k=top_k)

    # ── S06 BGE-M3 + CGVB ────────────────────────────────────────────────────
    elif name == "BGE-M3 + CGVB":
        return dense_retrieve(cgvb(), bge, e_bge, df, lang_info,
                               use_query_prefix=True, top_k=top_k)

    # ── S07 MizBERT + LLM-QE ─────────────────────────────────────────────────
    elif name == "MizBERT + LLM-QE":
        return dense_retrieve(llm_qe(), miz, e_miz, df, lang_info,
                               use_query_prefix=False, top_k=top_k)

    # ── S08 BGE-M3 + LLM-QE ──────────────────────────────────────────────────
    elif name == "BGE-M3 + LLM-QE":
        return dense_retrieve(llm_qe(), bge, e_bge, df, lang_info,
                               use_query_prefix=True, top_k=top_k)

    # ── S09 MizBERT + LLM-RR ─────────────────────────────────────────────────
    elif name == "MizBERT + LLM-RR":
        base = dense_retrieve([query], miz, e_miz, df, lang_info,
                               use_query_prefix=False, top_k=top_k * 2)
        return rr(base)[:top_k]

    # ── S10 BGE-M3 + LLM-RR ──────────────────────────────────────────────────
    elif name == "BGE-M3 + LLM-RR":
        base = dense_retrieve([query], bge, e_bge, df, lang_info,
                               use_query_prefix=True, top_k=top_k * 2)
        return rr(base)[:top_k]

    # ── S11 MizBERT + CGVB + LLM-RR ─────────────────────────────────────────
    elif name == "MizBERT + CGVB + LLM-RR":
        base = dense_retrieve(cgvb(), miz, e_miz, df, lang_info,
                               use_query_prefix=False, top_k=top_k * 2)
        return rr(base)[:top_k]

    # ── S12 BGE-M3 + CGVB + LLM-RR ──────────────────────────────────────────
    elif name == "BGE-M3 + CGVB + LLM-RR":
        base = dense_retrieve(cgvb(), bge, e_bge, df, lang_info,
                               use_query_prefix=True, top_k=top_k * 2)
        return rr(base)[:top_k]

    # ── S13 MizBERT + CGVB + LLM-QE + LLM-RR  (full hybrid MizBERT) ─────────
    elif name == "MizBERT + CGVB + LLM-QE + LLM-RR":
        base = dense_retrieve(cgvb_and_llm_qe(), miz, e_miz, df, lang_info,
                               use_query_prefix=False, top_k=top_k * 2)
        return rr(base)[:top_k]

    # ── S14 BGE-M3 + CGVB + LLM-QE + LLM-RR  (full hybrid BGE-M3) ───────────
    elif name == "BGE-M3 + CGVB + LLM-QE + LLM-RR":
        base = dense_retrieve(cgvb_and_llm_qe(), bge, e_bge, df, lang_info,
                               use_query_prefix=True, top_k=top_k * 2)
        return rr(base)[:top_k]

    else:
        raise ValueError(f"Unknown system: '{name}'. Choose from ALL_SYSTEMS.")

# ══════════════════════════════════════════════════════════════════════════════
# SUBJECT SUGGESTION  (used by app.py)
# ══════════════════════════════════════════════════════════════════════════════

def suggest_subjects(df: pd.DataFrame, embedder, corpus_embs: np.ndarray,
                     query: str, lang_info: dict, top_k: int = 5) -> list:
    """Return top-k unique subject headings most relevant to the query."""
    results = dense_retrieve(
        get_cgvb_variants(query, lang_info),
        embedder, corpus_embs, df, lang_info,
        use_query_prefix=False, top_k=20,
    )
    seen, subjects = set(), []
    for title in results:
        row = df[df["title"] == title]
        if row.empty:
            continue
        for s in str(row.iloc[0]["subjects"]).split(";"):
            s = s.strip()
            if s and s.lower() not in seen and len(s) > 3:
                seen.add(s.lower())
                subjects.append(s)
                if len(subjects) >= top_k:
                    return subjects
    return subjects

# ══════════════════════════════════════════════════════════════════════════════
# MODEL DOWNLOAD HELPER  (run once from CLI)
# ══════════════════════════════════════════════════════════════════════════════

def download_models():
    """
    Pre-download MizBERT and BGE-M3 from HuggingFace.
    Run once:  python retrieval_core.py --download
    """
    from sentence_transformers import SentenceTransformer, models as st_models
    print("Downloading MizBERT (robzchhangte/MizBERT)...")
    wm = st_models.Transformer("robzchhangte/MizBERT")
    pm = st_models.Pooling(wm.get_word_embedding_dimension(),
                            pooling_mode_mean_tokens=True)
    SentenceTransformer(modules=[wm, pm])
    print("  MizBERT OK")

    print("Downloading BGE-M3 (BAAI/bge-m3) — this is ~2.2 GB, please wait...")
    SentenceTransformer("BAAI/bge-m3")
    print("  BGE-M3 OK")
    print("All models downloaded.")


if __name__ == "__main__":
    import sys
    if "--download" in sys.argv:
        download_models()
    else:
        print("retrieval_core.py — shared retrieval engine")
        print(f"  {len(ALL_SYSTEMS)} systems registered: {', '.join(ALL_SYSTEMS)}")
        print("  Run with --download to pre-fetch MizBERT and BGE-M3.")
        print("  Import in app.py / evaluate_IPM_.py:")
        print("    from retrieval_core import load_backend, run_system, ALL_SYSTEMS, detect_language")
