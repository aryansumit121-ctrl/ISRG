import os
import re
import json
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

st.set_page_config(
    page_title="Semantic OPAC — MZU Library",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.stTextInput > div > div > input {
    font-size: 1.05rem !important;
    padding: 0.6rem 0.9rem !important;
    border-radius: 6px !important;
}
.lang-bar {
    display: flex; align-items: center; gap: 0.6rem;
    padding: 0.45rem 1rem; margin-bottom: 0.9rem;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 6px; font-size: 0.8rem; flex-wrap: wrap;
}
.ld-label  { font-size: 0.6rem; letter-spacing: 0.14em; text-transform: uppercase;
             color: rgba(255,255,255,0.3); }
.ld-flag   { font-size: 1rem; }
.ld-name   { font-weight: 600; color: #c8944a; }
.ld-route  { font-size: 0.68rem; padding: 0.1rem 0.5rem; border-radius: 3px;
             background: rgba(29,158,117,0.15); color: #5dcaa5; }
.ld-conf   { margin-left: auto; font-size: 0.62rem; color: rgba(255,255,255,0.22); }
.gap-badge {
    display: inline-flex; align-items: center; gap: 0.5rem;
    padding: 0.28rem 0.85rem; border-radius: 4px; margin-bottom: 0.7rem;
    font-size: 0.71rem; letter-spacing: 0.05em;
    background: rgba(80,180,100,0.08); color: rgba(120,200,130,0.85);
    border: 1px solid rgba(80,180,100,0.18);
}
.gap-badge.none {
    background: rgba(200,100,80,0.07); color: rgba(220,150,130,0.8);
    border-color: rgba(200,100,80,0.15);
}
.score-badge {
    display: inline-block; font-size: 0.7rem;
    padding: 0.1rem 0.45rem; border-radius: 3px;
    background: rgba(29,158,117,0.12); color: #5dcaa5;
}
.sys-badge {
    display: inline-block; font-size: 0.62rem;
    padding: 0.1rem 0.5rem; border-radius: 3px;
    background: rgba(100,140,220,0.12); color: rgba(160,190,240,0.8);
    margin-bottom: 0.4rem;
}
div[data-testid="stHorizontalBlock"] .stButton > button {
    background: rgba(255,255,255,0.04) !important;
    color: rgba(255,255,255,0.55) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 3px !important; font-size: 0.71rem !important;
    font-weight: 400 !important; padding: 0.2rem 0.5rem !important;
    width: 100% !important; white-space: normal !important;
    text-align: left !important; line-height: 1.4 !important;
    min-height: unset !important;
}
div[data-testid="stHorizontalBlock"] .stButton > button:hover {
    background: rgba(180,130,60,0.12) !important;
    border-color: rgba(180,130,60,0.35) !important;
    color: #c8944a !important;
}
.result-card {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 6px; padding: 0.85rem 1rem; margin-bottom: 0.6rem;
}
.result-title { font-weight: 600; font-size: 0.95rem; color: #e8e6e0; margin-bottom: 0.2rem; }
.result-meta  { font-size: 0.78rem; color: rgba(255,255,255,0.38); }
.result-lang  { display: inline-block; font-size: 0.65rem; padding: 0.1rem 0.4rem;
                border-radius: 3px; background: rgba(100,140,200,0.12);
                color: rgba(160,190,240,0.8); margin-left: 0.4rem; }
.tier-badge {
    display: inline-block; font-size: 0.6rem; padding: 0.1rem 0.5rem;
    border-radius: 3px; margin-left: 0.4rem; font-weight: 600;
    letter-spacing: 0.06em; text-transform: uppercase;
}
.tier-3 { background: rgba(200,148,74,0.15); color: #c8944a; }
.tier-2 { background: rgba(100,140,220,0.15); color: rgba(160,190,240,0.9); }
.tier-1 { background: rgba(29,158,117,0.15); color: #5dcaa5; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM REGISTRY  (S01–S14)
# ══════════════════════════════════════════════════════════════════════════════
ALL_SYSTEMS = [
    # Lexical baselines
    "Keyword",                              # S01
    "BM25",                                 # S02
    # Pure semantic
    "MizBERT",                              # S03
    "BGE-M3",                               # S04
    # + CGVB cultural expansion
    "MizBERT + CGVB",                       # S05  ← proposed model (default)
    "BGE-M3 + CGVB",                        # S06
    # + LLM query expansion only
    "MizBERT + LLM-QE",                     # S07
    "BGE-M3 + LLM-QE",                      # S08
    # + LLM reranking only
    "MizBERT + LLM-RR",                     # S09
    "BGE-M3 + LLM-RR",                      # S10
    # + CGVB + LLM reranking
    "MizBERT + CGVB + LLM-RR",             # S11
    "BGE-M3 + CGVB + LLM-RR",              # S12
    # Full hybrids (CGVB + QE + RR)
    "MizBERT + CGVB + LLM-QE + LLM-RR",   # S13
    "BGE-M3 + CGVB + LLM-QE + LLM-RR",    # S14
]

LLM_SYSTEMS = {s for s in ALL_SYSTEMS if "LLM" in s}

# ══════════════════════════════════════════════════════════════════════════════
# CGVB SKOS — DICTIONARY-VALIDATED (78 concepts, Lorrain 1898/1940 + JF + Glosbe)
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
    'zofate','krista',
}
MIZO_CONTEXT = {
    'mizo','mizoram','lushai','aizawl','chakma','bru',
    'reang','hmar','zomi','sakhua','tlawmngaihna','pathian',
    'zo','zofate','mizote',
}
UNICODE_BLOCKS = [
    (0x0900, 0x097F, "Hindi",     "Devanagari",  "🇮🇳"),
    (0x0980, 0x09FF, "Bengali",   "Bengali",     "🇮🇳"),
    (0x0A00, 0x0A7F, "Punjabi",   "Gurmukhi",    "🇮🇳"),
    (0x0A80, 0x0AFF, "Gujarati",  "Gujarati",    "🇮🇳"),
    (0x0B00, 0x0B7F, "Odia",      "Odia",        "🇮🇳"),
    (0x0B80, 0x0BFF, "Tamil",     "Tamil",       "🇮🇳"),
    (0x0C00, 0x0C7F, "Telugu",    "Telugu",      "🇮🇳"),
    (0x0C80, 0x0CFF, "Kannada",   "Kannada",     "🇮🇳"),
    (0x0D00, 0x0D7F, "Malayalam", "Malayalam",   "🇮🇳"),
    (0x0600, 0x06FF, "Urdu",      "Arabic",      "🇮🇳"),
    (0xABC0, 0xABFF, "Manipuri",  "Meitei Mayek","🇮🇳"),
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
    "thukhawchang":  ["testimony","witness","declaration",
                      "faith narrative","mizo testimony"],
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
    # Phrase-level mappings
    "mizo religion":    ["mizo sakhua","sakhua","pathian","mizo faith",
                         "mizo belief","kohhran","biak","kristian mizo",
                         "indigenous religion mizoram"],
    "mizo belief":      ["mizo sakhua","sakhua","pathian","thlarau",
                         "mizo faith","belief system"],
    "mizo culture":     ["mizo sakhua","sakhua","tlawmngaihna","mizo tradition",
                         "mizo custom","hnam","mizo way of life","mizo society"],
    "mizo tradition":   ["tlawmngaihna","sakhua","mizo custom","mizo ethics",
                         "mizo values","chawimawina","customary law mizoram"],
    "mizo society":     ["hnam","mipui","hnatlangpawl","mizo community",
                         "mizo social","inpawl","khawtlang"],
    "mizo history":     ["mizo chanchin","lushai hills","mizoram history",
                         "mizo past","nunhlui"],
    "mizo literature":  ["mizo ziak","mizo chanchinbu","mizo poem",
                         "mizo writing","thawnthu","hlahril"],
    "mizo music":       ["mizo hla","mizo song","mizo dance","cheraw",
                         "mizo traditional songs"],
    "mizo people":      ["lushai","mizo tribe","mizo community","hnam",
                         "mizo ethnic","zofate","mizote"],
    "mizo ethics":      ["tlawmngaihna","mizo values","mizo moral",
                         "mizo selflessness","self-sacrifice","altruism"],
    "mizo church":      ["kohhran","mizo christianity","presbyterian mizoram",
                         "christian congregation"],
    "mizo christianity":["kohhran","kristian","mizo church",
                         "mission mizoram","evangelical revival mizoram"],
    "mizo language":    ["lushai language","mizo dialect","mizo linguistics",
                         "zotawng","tawng"],
    "mizoram":          ["mizo","lushai hills","northeast india mizo","ramri","zonun"],
    "northeast india":  ["mizoram","mizo","lushai","hmar","zomi","chakma","lairam"],
    "indigenous":       ["mizo","tribal mizoram","sakhua","tlawmngaihna",
                         "indigenous people"],
    "tribal":           ["mizo tribe","mizo traditional","mizoram tribal","hmar","hnam"],
    "community":        ["mipui","inpawl","hnatlangpawl","mizo society","khawtlang"],
    "solidarity":       ["tlawmngaihna","mizo community","inpawl",
                         "self-sacrifice","altruism"],
    "freedom":          ["zalenna","mizo independence","mizoram freedom",
                         "liberty","autonomy"],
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
    "religion":"religion","sakhua":"sakhua","belief":"belief",
    "culture":"mizo culture","tradition":"mizo tradition","society":"mizo society",
    "history":"mizo history","literature":"mizo literature","music":"mizo music",
    "people":"mizo people","ethics":"mizo ethics","church":"mizo church",
    "christianity":"mizo christianity","language":"mizo language",
    "indigenous":"indigenous","tribal":"tribal","community":"community",
    "solidarity":"solidarity","freedom":"freedom","library":"library",
    "love":"love","hope":"hope","education":"education",
    "biography":"biography","hero":"hero","heaven":"heaven",
    "conflict":"conflict","spirit":"spirit","honour":"honour",
    "family":"family","children":"children","poetry":"poetry",
    "fiction":"fiction","marriage":"marriage","cooperation":"cooperation",
    "identity":"identity","history":"history",
    "tlawmngaihna":"tlawmngaihna","kohhran":"kohhran","pathian":"pathian",
    "hnam":"hnam","zalenna":"zalenna","inpawl":"inpawl","thlarau":"thlarau",
    "pialral":"pialral","chanchin":"chanchin","zirna":"zirna","lungawi":"lungawi",
    "tawng":"tawng","zotawng":"zotawng","hringnun":"hringnun","naupang":"naupang",
    "buaina":"buaina","beiseina":"beiseina","hmangaihna":"hmangaihna",
    "hmangaih":"hmangaih","khawvel":"khawvel","thawnthu":"thawnthu",
    "hlahril":"hlahril","pasaltha":"pasaltha","khuangchera":"khuangchera",
    "lungrualna":"lungrualna","zofate":"zofate","mizote":"mizote",
    "chhung":"chhung","mipui":"mipui","nunna":"nunna","thlirna":"thlirna",
    "chawimawina":"chawimawina","hnatlangpawl":"hnatlangpawl","biak":"biak",
    "kristian":"kristian","khawtlang":"khawtlang","nunhlui":"nunhlui",
    "thangzawra":"thangzawra","keimah":"keimah",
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
                "route": "indic", "confidence": int((counts[best]/total)*100)}
    mizo_hits = words & (MIZO_WORDS - COMMON)
    if mizo_hits:
        return {"name": "Mizo (Lushai)", "script": "Romanised Mizo",
                "flag": "🇮🇳", "route": "mizo",
                "confidence": min(100, len(mizo_hits) * 35)}
    if words & MIZO_CONTEXT:
        return {"name": "English (Mizo context)", "script": "Latin",
                "flag": "🇬🇧", "route": "mizo_context", "confidence": 90}
    return {"name": "English", "script": "Latin",
            "flag": "🇬🇧", "route": "english", "confidence": 100}


def get_cgvb_variants(query: str, lang_info: dict) -> list:
    """CGVB-SKOS expansion — returns query + all culturally grounded variants."""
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
Return ONLY a JSON array of strings. No explanation. No markdown. Example: ["term1","term2"]

Query: {query}"""

@st.cache_data(ttl=3600, show_spinner=False)
def llm_expand_query(query: str, model: str = "llama2") -> list:
    """Expand query using local Ollama. Returns [query] + expansions."""
    try:
        import urllib.request
        payload = json.dumps({
            "model": model,
            "prompt": LLM_QE_PROMPT.format(query=query),
            "stream": False,
            "options": {"temperature": 0.2},
        }).encode()
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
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

@st.cache_data(ttl=3600, show_spinner=False)
def llm_rerank(query: str, titles: list, model: str = "llama2") -> list:
    """Rerank titles using Ollama. Returns reordered titles."""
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
            "http://localhost:11434/api/generate",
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
@st.cache_resource(show_spinner="Loading retrieval models — please wait…")
def load_backend():
    from sentence_transformers import SentenceTransformer, models as st_models

    # ── Corpus ────────────────────────────────────────────────────────────────
    df = None
    for fname in ["opac_mzu_master.csv", "opac_demo.csv"]:
        if os.path.exists(fname):
            df = pd.read_csv(fname)
            break
    if df is None:
        st.error("Corpus file not found. Place opac_mzu_master.csv or opac_demo.csv in the app directory.")
        st.stop()
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    for col in ["title", "author", "subjects", "notes_contents", "language", "call_no"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("")
    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)
    df["semantic_text"] = (
        (df["title"] + " ") * 3 +
        (df["subjects"] + " ") * 2 +
        df["notes_contents"] + " " +
        df["author"]
    )

    # ── MizBERT ───────────────────────────────────────────────────────────────
    word_model = st_models.Transformer("robzchhangte/MizBERT")
    pool_model = st_models.Pooling(
        word_model.get_word_embedding_dimension(),
        pooling_mode_mean_tokens=True,
    )
    mizbert = SentenceTransformer(modules=[word_model, pool_model])
    cache_miz = "embs_mizbert.npy"
    if os.path.exists(cache_miz) and np.load(cache_miz).shape[0] == len(df):
        embs_miz = np.load(cache_miz)
    else:
        embs_miz = mizbert.encode(
            df["semantic_text"].tolist(),
            show_progress_bar=False, batch_size=16,
        )
        np.save(cache_miz, embs_miz)

    # ── BGE-M3 (SOTA) ─────────────────────────────────────────────────────────
    bgem3 = SentenceTransformer("BAAI/bge-m3")
    cache_bge = "embs_bgem3.npy"
    if os.path.exists(cache_bge) and np.load(cache_bge).shape[0] == len(df):
        embs_bge = np.load(cache_bge)
    else:
        passages = ["passage: " + t for t in df["semantic_text"].tolist()]
        embs_bge = bgem3.encode(
            passages, show_progress_bar=False, batch_size=8,
            normalize_embeddings=True,
        )
        np.save(cache_bge, embs_bge)

    # ── BM25 ──────────────────────────────────────────────────────────────────
    tokenized = [
        re.findall(r"[a-zA-Z']+", t.lower())
        for t in df["semantic_text"].tolist()
    ]
    bm25 = BM25Okapi(tokenized)

    return df, mizbert, embs_miz, bgem3, embs_bge, bm25


# ══════════════════════════════════════════════════════════════════════════════
# RETRIEVAL PRIMITIVES
# ══════════════════════════════════════════════════════════════════════════════
def _mizo_boost(scores, query, df, lang_info):
    if lang_info and lang_info["route"] in ("mizo", "mizo_context"):
        scores = scores + (df["language"].str.lower().str.strip() == "mizo").values * 0.03
        scores = scores + df["title"].str.lower().str.contains(
            r"sakhua|tlawmngaihna|kohhran|pathian|lushai|chanchin|hnam"
            r"|zalenna|chawimawina|kristian|thlarau|inpawl|hnatlangpawl",
            regex=True, na=False,
        ).values * 0.04
    return scores


def dense_retrieve(variants, embedder, corpus_embs, df, top_k,
                   use_query_prefix=False, lang_info=None):
    """Dense retrieval with max-pooling over query variants."""
    all_scores = []
    for v in variants:
        text = f"query: {v}" if use_query_prefix else v
        q_emb = embedder.encode([text], normalize_embeddings=use_query_prefix)
        all_scores.append(cosine_similarity(q_emb, corpus_embs)[0])
    scores = np.max(all_scores, axis=0)
    scores = _mizo_boost(scores, variants[0], df, lang_info)
    df_tmp = df.copy()
    df_tmp["score"] = np.round(scores, 4)
    return df_tmp.sort_values("score", ascending=False).head(top_k)[
        ["call_no", "title", "author", "language", "score"]
    ].reset_index(drop=True)


def keyword_search(query, df, top_k):
    terms = [t.strip() for t in query.lower().split() if len(t.strip()) > 1]
    if not terms:
        return pd.DataFrame()
    lex = (df["title"].fillna("") + " " + df["subjects"].fillna("")).str.lower()
    scores = lex.apply(
        lambda text: sum(
            bool(re.search(r'\b' + re.escape(t) + r'\b', text))
            for t in terms
        )
    )
    matched = df[scores > 0].copy()
    if matched.empty:
        return pd.DataFrame()
    matched["score"] = scores[scores > 0]
    return matched.sort_values("score", ascending=False).head(top_k)[
        ["call_no", "title", "author", "language", "score"]
    ].reset_index(drop=True)


def bm25_search(query, df, bm25_index, top_k):
    tokens = re.findall(r"[a-zA-Z']+", query.lower())
    if not tokens:
        return pd.DataFrame()
    scores = bm25_index.get_scores(tokens)
    df_tmp = df.copy()
    df_tmp["score"] = np.round(scores, 4)
    result = df_tmp[df_tmp["score"] > 0].sort_values("score", ascending=False).head(top_k)
    if result.empty:
        return pd.DataFrame()
    return result[["call_no", "title", "author", "language", "score"]].reset_index(drop=True)


def _apply_llm_rerank(base_df, query, top_k, ollama_model):
    """Helper: rerank a DataFrame of results and return top_k rows."""
    if base_df.empty:
        return base_df
    titles = base_df["title"].tolist()
    reranked = llm_rerank(query, titles, model=ollama_model)
    base_df["_order"] = base_df["title"].apply(
        lambda t: reranked.index(t) if t in reranked else 999
    )
    return (
        base_df.sort_values("_order")
        .head(top_k)
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )


# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM DISPATCHER  (S01–S14)
# ══════════════════════════════════════════════════════════════════════════════
def run_system(name, query, lang_info, df,
               mizbert, embs_miz, bgem3, embs_bge,
               bm25_index, top_k, ollama_model):
    """Dispatcher for all 14 retrieval systems (S01–S14)."""

    cgvb  = get_cgvb_variants(query, lang_info)
    fetch = top_k * 2  # retrieve wider pool before reranking

    def llm_qe():
        return llm_expand_query(query, model=ollama_model)

    def cgvb_plus_llm_qe():
        return list(dict.fromkeys(cgvb + llm_qe()))

    # S01
    if name == "Keyword":
        return keyword_search(query, df, top_k)
    # S02
    elif name == "BM25":
        return bm25_search(query, df, bm25_index, top_k)
    # S03
    elif name == "MizBERT":
        return dense_retrieve([query], mizbert, embs_miz, df, top_k,
                               lang_info=lang_info)
    # S04
    elif name == "BGE-M3":
        return dense_retrieve([query], bgem3, embs_bge, df, top_k,
                               use_query_prefix=True)
    # S05
    elif name == "MizBERT + CGVB":
        return dense_retrieve(cgvb, mizbert, embs_miz, df, top_k,
                               lang_info=lang_info)
    # S06
    elif name == "BGE-M3 + CGVB":
        return dense_retrieve(cgvb, bgem3, embs_bge, df, top_k,
                               use_query_prefix=True)
    # S07
    elif name == "MizBERT + LLM-QE":
        return dense_retrieve(llm_qe(), mizbert, embs_miz, df, top_k,
                               lang_info=lang_info)
    # S08
    elif name == "BGE-M3 + LLM-QE":
        return dense_retrieve(llm_qe(), bgem3, embs_bge, df, top_k,
                               use_query_prefix=True)
    # S09
    elif name == "MizBERT + LLM-RR":
        base = dense_retrieve([query], mizbert, embs_miz, df, fetch,
                               lang_info=lang_info)
        return _apply_llm_rerank(base, query, top_k, ollama_model)
    # S10
    elif name == "BGE-M3 + LLM-RR":
        base = dense_retrieve([query], bgem3, embs_bge, df, fetch,
                               use_query_prefix=True)
        return _apply_llm_rerank(base, query, top_k, ollama_model)
    # S11
    elif name == "MizBERT + CGVB + LLM-RR":
        base = dense_retrieve(cgvb, mizbert, embs_miz, df, fetch,
                               lang_info=lang_info)
        return _apply_llm_rerank(base, query, top_k, ollama_model)
    # S12
    elif name == "BGE-M3 + CGVB + LLM-RR":
        base = dense_retrieve(cgvb, bgem3, embs_bge, df, fetch,
                               use_query_prefix=True)
        return _apply_llm_rerank(base, query, top_k, ollama_model)
    # S13
    elif name == "MizBERT + CGVB + LLM-QE + LLM-RR":
        base = dense_retrieve(cgvb_plus_llm_qe(), mizbert, embs_miz, df, fetch,
                               lang_info=lang_info)
        return _apply_llm_rerank(base, query, top_k, ollama_model)
    # S14
    elif name == "BGE-M3 + CGVB + LLM-QE + LLM-RR":
        base = dense_retrieve(cgvb_plus_llm_qe(), bgem3, embs_bge, df, fetch,
                               use_query_prefix=True)
        return _apply_llm_rerank(base, query, top_k, ollama_model)

    return pd.DataFrame()


def suggest_subjects(df, mizbert, embs, query, lang_info, top_k=5):
    variants = get_cgvb_variants(query, lang_info)
    all_scores = [cosine_similarity(mizbert.encode([v]), embs)[0] for v in variants]
    scores = np.max(all_scores, axis=0)
    df_tmp = df.copy()
    df_tmp["score"] = scores
    top_docs = df_tmp.sort_values("score", ascending=False).head(top_k * 3)
    return (
        top_docs["subjects"].dropna()
        .str.split(";").explode().str.strip()
        .value_counts().head(5).index.tolist()
    )


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
if os.path.exists("assets/mzu_logo.png"):
    st.sidebar.image("assets/mzu_logo.png", width=120)

st.sidebar.markdown("### Semantic OPAC")
st.sidebar.markdown(
    "**Department of Library & Information Science**  \nMizoram University"
)
st.sidebar.markdown("---")

st.sidebar.markdown("#### Retrieval System")
selected_system = st.sidebar.selectbox(
    "Active system", ALL_SYSTEMS,
    index=ALL_SYSTEMS.index("MizBERT + CGVB"),
    help="S01–S14. LLM systems (S07–S14) require Ollama running locally.",
)

compare_mode = st.sidebar.checkbox(
    "Compare all systems", value=False,
    help="Run all 14 systems and display results side-by-side.",
)

st.sidebar.markdown("---")
st.sidebar.markdown("#### Settings")
top_k = st.sidebar.slider("Results to show", 1, 10, 5)
show_scores = st.sidebar.checkbox("Show similarity scores", value=True)
ollama_model = st.sidebar.text_input(
    "Ollama model", value="llama2",
    help="Local Ollama model for LLM-QE and LLM-RR systems (e.g. llama2, llama3.1)",
)
include_llm = st.sidebar.checkbox(
    "Include LLM systems in comparison", value=False,
    help="LLM systems are slow — uncheck to compare only lexical and semantic systems.",
)

st.sidebar.markdown("---")
st.sidebar.markdown("#### Example queries")
example_queries = [
    # Tier 3 — ISRG gap (Mizo-language terms)
    "sakhua", "tlawmngaihna", "kohhran", "zalenna",
    "inpawl", "chawimawina", "hmangaihna", "buaina",
    # Tier 2 — cross-lingual (English → Mizo metadata)
    "mizo culture", "mizo religion", "community solidarity",
    "social life of Mizo people", "Mizo Christianity",
    # Tier 1 — full vocab match
    "development of public library in Mizoram",
    "Kristian theology leh Mizo society",
    "zalenna leh Mizo thlirna",
]
for eq in example_queries:
    if st.sidebar.button(eq, key=f"ex_{eq}"):
        st.session_state["chip_query"] = eq
        st.session_state["trigger_search"] = True

st.sidebar.markdown("---")
st.sidebar.markdown("#### System Info")
st.sidebar.markdown(
    "**CGVB:** 78 concepts · Lorrain (1898/1940) · JF Laldailova · Glosbe  \n"
    "**Corpus:** MZU Library OPAC  \n"
    "**SOTA:** BGE-M3 (Chen et al., 2024)  \n"
    "**LLM:** LLaMA 2 via Ollama"
)

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
_, col_c, _ = st.columns([1, 1, 1])
with col_c:
    if os.path.exists("assets/mzu_logo.png"):
        st.image("assets/mzu_logo.png", width=160)

st.markdown(
    "<h2 style='text-align:center;margin-bottom:0;'>"
    "AI-Assisted Semantic OPAC</h2>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;font-size:14px;margin-top:2px;"
    "color:rgba(255,255,255,0.45);'>"
    "MizBERT · BGE-M3 · CGVB-SKOS · BM25 · LLaMA 2"
    " · LLM-QE · LLM-RR · Mizoram University Library</p>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;font-size:12px;margin-top:0;"
    "color:rgba(255,255,255,0.25);'>"
    "Department of Library &amp; Information Science · 14 Retrieval Systems (S01–S14)</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# SEARCH INPUT
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.get("chip_query"):
    default_q = st.session_state.pop("chip_query")
    st.session_state["trigger_search"] = True
else:
    default_q = st.session_state.get("last_query", "")

query = st.text_input(
    "Search catalogue",
    value=default_q,
    placeholder="e.g., mizo religion · sakhua · tlawmngaihna · community solidarity…",
    key="search_input",
)

if st.session_state.pop("trigger_search", False):
    st.session_state["last_query"] = query

# ── Language detection bar ────────────────────────────────────────────────────
if query.strip():
    lang_info = detect_language(query)
    route_labels = {
        "mizo":         "MizBERT · Mizo mode · CGVB active",
        "mizo_context": "MizBERT · Mizo-context mode · CGVB active",
        "indic":        "MizBERT · Indic script",
        "english":      "MizBERT · English + CGVB expansion",
    }
    route_label = route_labels.get(lang_info["route"], "MizBERT")
    st.markdown(
        '<div class="lang-bar">'
        '<span class="ld-label">Detected</span>'
        f'<span class="ld-flag">{lang_info["flag"]}</span>'
        f'<span class="ld-name">{lang_info["name"]}</span>'
        f'<span class="ld-route">{route_label}</span>'
        f'<span class="ld-conf">confidence {lang_info["confidence"]}%</span>'
        '</div>',
        unsafe_allow_html=True,
    )
else:
    lang_info = None

# ══════════════════════════════════════════════════════════════════════════════
# EXECUTE SEARCH
# ══════════════════════════════════════════════════════════════════════════════
if query.strip():
    lang_info = detect_language(query)
    df, mizbert, embs_miz, bgem3, embs_bge, bm25_index = load_backend()

    # ── Compare mode — all systems side by side ───────────────────────────────
    if compare_mode:
        systems_to_run = [
            s for s in ALL_SYSTEMS
            if include_llm or s not in LLM_SYSTEMS
        ]
        st.markdown(f"### System Comparison ({len(systems_to_run)} systems)")
        if not include_llm:
            st.caption(
                "LLM systems hidden — enable 'Include LLM systems' in the sidebar "
                "if Ollama is running locally on port 11434."
            )

        cols_per_row = 3
        for row_start in range(0, len(systems_to_run), cols_per_row):
            row_systems = systems_to_run[row_start:row_start + cols_per_row]
            cols = st.columns(len(row_systems))
            for col, sys_name in zip(cols, row_systems):
                with col:
                    sys_code = f"S{str(ALL_SYSTEMS.index(sys_name)+1).zfill(2)}"
                    st.markdown(
                        f'<div class="sys-badge">{sys_code} · {sys_name}</div>',
                        unsafe_allow_html=True,
                    )
                    with st.spinner(""):
                        result = run_system(
                            sys_name, query, lang_info, df,
                            mizbert, embs_miz, bgem3, embs_bge,
                            bm25_index, top_k, ollama_model,
                        )
                    if result.empty:
                        st.caption("No results")
                    else:
                        for _, row in result.iterrows():
                            score_str = (
                                f" · {row.get('score', 0):.3f}"
                                if show_scores and "score" in row else ""
                            )
                            st.markdown(
                                f'<div class="result-card" style="padding:0.5rem 0.7rem">'
                                f'<div class="result-title" style="font-size:0.82rem">'
                                f'{row["title"][:55]}{"…" if len(row["title"])>55 else ""}'
                                f'</div>'
                                f'<div class="result-meta">'
                                f'{str(row.get("author",""))[:28] or "—"}{score_str}'
                                f'</div></div>',
                                unsafe_allow_html=True,
                            )

    # ── Single system mode ────────────────────────────────────────────────────
    else:
        with st.spinner(f"Searching with {selected_system}…"):
            result = run_system(
                selected_system, query, lang_info, df,
                mizbert, embs_miz, bgem3, embs_bge,
                bm25_index, top_k, ollama_model,
            )

        # Result count badge
        if result.empty:
            st.markdown(
                '<div class="gap-badge none">No results found for this query</div>',
                unsafe_allow_html=True,
            )
        else:
            sys_code = f"S{str(ALL_SYSTEMS.index(selected_system)+1).zfill(2)}"
            n = len(result)
            st.markdown(
                f'<div class="gap-badge">✦ {sys_code} · {selected_system} · '
                f'{n} result{"s" if n != 1 else ""} found</div>',
                unsafe_allow_html=True,
            )

        # Two-column: keyword baseline vs selected system
        col_ref, col_main = st.columns([1, 1.2])

        with col_ref:
            st.subheader("Keyword baseline (S01)")
            kw_result = keyword_search(query, df, top_k)
            if kw_result.empty:
                st.markdown(
                    "<div style='padding:1.2rem;background:rgba(255,255,255,0.02);"
                    "border:1px solid rgba(255,255,255,0.06);border-radius:6px;"
                    "font-size:0.85rem;color:rgba(255,255,255,0.3);text-align:center'>"
                    "No keyword matches found</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.dataframe(kw_result, use_container_width=True)

        with col_main:
            sys_code = f"S{str(ALL_SYSTEMS.index(selected_system)+1).zfill(2)}"
            st.subheader(f"{sys_code} · {selected_system}")
            if result.empty:
                st.caption("No results.")
            else:
                for _, row in result.iterrows():
                    score_str = f"{row.get('score', 0):.4f}" if show_scores else ""
                    lang_badge = (
                        f'<span class="result-lang">{row["language"]}</span>'
                        if row.get("language") else ""
                    )
                    score_badge = (
                        f'<span class="score-badge">{score_str}</span>'
                        if show_scores else ""
                    )
                    st.markdown(
                        f'<div class="result-card">'
                        f'<div class="result-title">{row["title"]}'
                        f'{lang_badge}</div>'
                        f'<div class="result-meta">'
                        f'{row.get("author","") or "—"} &nbsp;·&nbsp; '
                        f'{row.get("call_no","") or "—"}'
                        f'&nbsp;&nbsp;{score_badge}'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )

        # ── Subject suggestions ───────────────────────────────────────────────
        st.markdown("### 🔖 Suggested Subject Headings")
        subjects = suggest_subjects(df, mizbert, embs_miz, query, lang_info)
        if subjects:
            chip_cols = st.columns(len(subjects))
            for ci, s in enumerate(subjects):
                with chip_cols[ci]:
                    if st.button(s, key=f"subj_{ci}"):
                        st.session_state["chip_query"] = s
                        st.session_state["trigger_search"] = True
                        st.rerun()
        else:
            st.markdown("_No subject suggestions available._")

        # ── CGVB expansion info ───────────────────────────────────────────────
        cgvb_variants = get_cgvb_variants(query, lang_info)
        if len(cgvb_variants) > 1:
            with st.expander(
                f"CGVB-SKOS expansion — {len(cgvb_variants)} variants generated"
            ):
                st.markdown(
                    "Culturally Grounded Vocabulary Bridging (CGVB) expanded "
                    "this query using 78 Mizo concepts validated against "
                    "Lorrain (1898/1940), JF Laldailova, and Glosbe dictionaries:"
                )
                for v in cgvb_variants:
                    st.markdown(f"- `{v}`")

        # ── LLM expansion info (if LLM system selected) ───────────────────────
        if "LLM-QE" in selected_system:
            llm_variants = llm_expand_query(query, model=ollama_model)
            if len(llm_variants) > 1:
                with st.expander(
                    f"LLM query expansion ({ollama_model}) — "
                    f"{len(llm_variants)-1} terms added"
                ):
                    st.markdown(
                        f"LLaMA 2 ({ollama_model}) expanded this query with:"
                    )
                    for v in llm_variants[1:]:
                        st.markdown(f"- `{v}`")

else:
    st.markdown(
        "<div style='text-align:center;padding:4rem 0;"
        "color:rgba(255,255,255,0.18);font-style:italic;'>"
        "Enter a query to search — supports English, Mizo (Lushai), and Indic scripts"
        "</div>",
        unsafe_allow_html=True,
    )
