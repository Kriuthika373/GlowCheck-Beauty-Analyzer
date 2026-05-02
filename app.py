"""
================================================================
  GLOWCHECK — Beauty Product Safety Analyzer
  NLP Project | Module 6 | Pretrained Transformers + ML
================================================================
"""

import gradio as gr
import pandas as pd
import numpy as np
import re, os, warnings
warnings.filterwarnings("ignore")

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

for pkg in ['punkt','stopwords','wordnet','punkt_tab']:
    nltk.download(pkg, quiet=True)

# ================================================================
#  KNOWLEDGE BASE
# ================================================================

ALLERGEN_MAP = {
    "peanut":    ["arachis oil","peanut oil","groundnut oil","arachis hypogaea","peanut extract"],
    "gluten":    ["wheat germ oil","triticum vulgare","barley extract","hydrolyzed wheat protein","wheat starch","avena sativa"],
    "soy":       ["soybean oil","glycine soja","soy extract","hydrolyzed soy protein"],
    "tree nut":  ["almond oil","prunus amygdalus","walnut oil","juglans regia","macadamia oil","hazelnut oil","corylus avellana","cashew"],
    "dairy":     ["milk protein","lactose","casein","whey protein","lactis protein"],
    "egg":       ["egg protein","albumin","ovum","egg yolk extract","lysozyme"],
    "shellfish": ["shrimp extract","crab extract","chitosan","crustacean"],
    "fish":      ["cod liver oil","fish extract","fish collagen","salmon extract"],
    "latex":     ["natural rubber","latex","caoutchouc"],
    "fragrance": ["parfum","fragrance","linalool","limonene","citronellol","geraniol","eugenol","cinnamal"],
    "alcohol":   ["ethanol","isopropyl alcohol","denatured alcohol","alcohol denat"],
    "paraben":   ["methylparaben","propylparaben","butylparaben","ethylparaben"],
    "sulfate":   ["sodium lauryl sulfate","sls","sodium laureth sulfate","sles"],
    "nickel":    ["nickel sulfate","nickel"],
    "lanolin":   ["lanolin","wool wax","adeps lanae"],
}

SKIN_TYPE_DB = {
    "oily":        {"good":["salicylic acid","niacinamide","hyaluronic acid","glycolic acid","retinol","zinc","kaolin","tea tree","witch hazel","lactic acid","green tea extract"],"bad":["coconut oil","cocoa butter","shea butter","mineral oil","lanolin","lauric acid"]},
    "dry":         {"good":["hyaluronic acid","glycerin","ceramides","shea butter","jojoba oil","argan oil","squalane","aloe vera","vitamin e","tocopherol","panthenol"],"bad":["salicylic acid","benzoyl peroxide","alcohol denat","witch hazel"]},
    "sensitive":   {"good":["aloe vera","chamomile","centella asiatica","oat extract","allantoin","bisabolol","ceramides","panthenol","zinc oxide"],"bad":["fragrance","parfum","alcohol denat","salicylic acid","glycolic acid","retinol","parabens"]},
    "combination": {"good":["niacinamide","hyaluronic acid","salicylic acid","aloe vera","glycerin","jojoba oil","green tea extract"],"bad":["coconut oil","mineral oil"]},
    "normal":      {"good":["hyaluronic acid","vitamin c","niacinamide","retinol","glycerin","peptides"],"bad":[]},
}

INGREDIENT_INFO = {
    "niacinamide":      {"role":"Brightening","benefit":"Reduces pores, controls oil, fades dark spots","safe_for":["oily","combination","normal"]},
    "hyaluronic acid":  {"role":"Hydration","benefit":"Attracts and retains moisture in skin","safe_for":["all"]},
    "salicylic acid":   {"role":"Exfoliant","benefit":"Unclogs pores, treats acne","safe_for":["oily","combination"]},
    "glycerin":         {"role":"Humectant","benefit":"Draws water into the skin","safe_for":["all"]},
    "ceramides":        {"role":"Barrier repair","benefit":"Strengthens skin barrier, prevents moisture loss","safe_for":["all"]},
    "retinol":          {"role":"Anti-aging","benefit":"Boosts collagen, reduces wrinkles","safe_for":["normal","dry"]},
    "vitamin c":        {"role":"Antioxidant","benefit":"Brightens skin, fights free radicals","safe_for":["all"]},
    "aloe vera":        {"role":"Soothing","benefit":"Calms irritation and redness","safe_for":["all"]},
    "shea butter":      {"role":"Emollient","benefit":"Deep moisturizing and skin softening","safe_for":["dry","normal"]},
    "centella asiatica":{"role":"Healing","benefit":"Repairs skin barrier, reduces inflammation","safe_for":["sensitive","all"]},
    "zinc oxide":       {"role":"Protection","benefit":"Sun protection and soothing properties","safe_for":["sensitive","all"]},
    "tea tree":         {"role":"Antibacterial","benefit":"Fights acne-causing bacteria","safe_for":["oily"]},
    "arachis oil":      {"role":"Emollient","benefit":"Moisturizing oil — CONTAINS PEANUT","safe_for":[]},
    "fragrance":        {"role":"Scent","benefit":"Adds fragrance — may cause irritation","safe_for":[]},
    "methylparaben":    {"role":"Preservative","benefit":"Prevents bacterial growth — may irritate sensitive skin","safe_for":[]},
}

SKIN_KEYWORDS = {
    "oily":        ["oily","greasy","shiny","acne","pimple","sebum","breakout","acne-prone"],
    "dry":         ["dry","flaky","tight","dull","dehydrated","rough","peeling"],
    "sensitive":   ["sensitive","redness","irritation","reactive","eczema","rosacea"],
    "combination": ["combination","t-zone","mixed","oily nose","dry cheeks"],
    "normal":      ["normal","balanced"],
}

ALLERGEN_KEYWORDS = {
    "peanut":    ["peanut","groundnut","arachis"],
    "gluten":    ["gluten","wheat","barley","celiac"],
    "soy":       ["soy","soybean","soya"],
    "tree nut":  ["tree nut","almond","walnut","hazelnut","cashew","pistachio"],
    "dairy":     ["dairy","milk","lactose","casein"],
    "egg":       ["egg","albumin"],
    "shellfish": ["shellfish","shrimp","crab","lobster","prawn"],
    "fish":      ["fish","seafood"],
    "latex":     ["latex","rubber"],
    "fragrance": ["fragrance allergy","perfume allergy","scent allergy"],
    "paraben":   ["paraben"],
    "sulfate":   ["sulfate","sulphate","sls"],
    "alcohol":   ["alcohol allergy"],
}

# ================================================================
#  NLP PREPROCESSOR
# ================================================================

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        try: self.stop_words = set(stopwords.words("english"))
        except: self.stop_words = set()

    def clean(self,text):
        text = text.lower().strip()
        text = re.sub(r"[^a-zA-Z0-9\s,.\-]"," ",text)
        return re.sub(r"\s+"," ",text)

    def tokenize(self,text):
        try: return word_tokenize(text)
        except: return text.split()

    def lemmatize(self,tokens):
        return [self.lemmatizer.lemmatize(t) for t in tokens if t not in self.stop_words and len(t)>1]

    def preprocess(self,text):
        c=self.clean(text); t=self.tokenize(c); l=self.lemmatize(t)
        return c,t,l

# ================================================================
#  ML MODEL
# ================================================================

class CosmeticMLModel:
    def __init__(self):
        self.vectorizer    = TfidfVectorizer(max_features=500, ngram_range=(1,2))
        self.classifier    = RandomForestClassifier(n_estimators=100, random_state=42)
        self.label_encoder = LabelEncoder()
        self.is_trained    = False
        self.products_df   = None
        self.product_names = []
        self.accuracy      = None

    def train(self, csv_path):
        try:
            df = pd.read_csv(csv_path)
            df.columns = [c.strip().lower().replace(" ","_") for c in df.columns]
            ic  = next((c for c in df.columns if "ingred" in c), None)
            nc  = next((c for c in df.columns if "name" in c or "product" in c), None)
            scs = [c for c in ["oily","dry","sensitive","combination","normal"] if c in df.columns]
            if not ic: return False
            self.products_df   = df
            self.product_names = df[nc].dropna().astype(str).tolist() if nc else [f"Product {i+1}" for i in range(len(df))]
            if scs:
                recs = []
                for _,row in df.iterrows():
                    it = str(row.get(ic,""))
                    if not it or it=="nan": continue
                    suitable = [s for s in scs if not pd.isna(row.get(s)) and int(row.get(s,0))==1]
                    if suitable: recs.append({"ingredients":it,"skin_type":suitable[0]})
                if len(recs)>=10:
                    tdf=pd.DataFrame(recs)
                    X=self.vectorizer.fit_transform(tdf["ingredients"])
                    y=self.label_encoder.fit_transform(tdf["skin_type"])
                    Xt,Xe,yt,ye=train_test_split(X,y,test_size=0.2,random_state=42)
                    self.classifier.fit(Xt,yt)
                    self.accuracy=round(accuracy_score(ye,self.classifier.predict(Xe))*100,1)
                    self.is_trained=True
            return True
        except Exception as e:
            print(f"Training error: {e}"); return False

    def predict(self, text):
        if not self.is_trained: return {}
        try:
            X=self.vectorizer.transform([text])
            p=self.classifier.predict(X)[0]
            pr=self.classifier.predict_proba(X)[0]
            return {"skin_type":self.label_encoder.inverse_transform([p])[0],"confidence":round(max(pr)*100,1)}
        except: return {}

    def get_ingredients(self, name):
        if self.products_df is None: return ""
        df=self.products_df
        ic=next((c for c in df.columns if "ingred" in c),None)
        nc=next((c for c in df.columns if "name" in c or "product" in c),None)
        if nc and ic:
            m=df[df[nc].astype(str)==name]
            if not m.empty: return str(m.iloc[0][ic])
        return ""

# ================================================================
#  STARTUP
# ================================================================

print("\n"+"="*50)
print("  GLOWCHECK — Loading AI Models")
print("="*50)

preprocessor = TextPreprocessor()
ml_model     = CosmeticMLModel()

try:
    ner_model = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple", device=-1)
    print("  ✓ BERT NER ready")
except Exception as e:
    print(f"  ✗ BERT: {e}"); ner_model = None

try:
    zs_model = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=-1)
    print("  ✓ BART Zero-Shot ready")
except Exception as e:
    print(f"  ✗ BART: {e}"); zs_model = None

DATASET_PATH = "cosmetic_final_bhuvaneshwari.csv"
dataset_ok   = False
if os.path.exists(DATASET_PATH):
    dataset_ok = ml_model.train(DATASET_PATH)
    print(f"  ✓ Dataset trained — {len(ml_model.products_df)} products, accuracy {ml_model.accuracy}%")
else:
    print("  ⚠ Dataset not found — rule-based mode")
print("="*50+"\n")

# ================================================================
#  ANALYSIS LOGIC
# ================================================================

def detect_skin(text):
    tl=text.lower()
    sc={s:sum(1 for k in kws if k in tl) for s,kws in SKIN_KEYWORDS.items()}
    sc={k:v for k,v in sc.items() if v>0}
    return max(sc,key=sc.get) if sc else "normal"

def detect_allergens(text):
    tl=text.lower()
    return [a for a,kws in ALLERGEN_KEYWORDS.items() if any(k in tl for k in kws)]

def parse_ing(text):
    return [p.strip().lower() for p in re.split(r"[,;\n]+",text) if len(p.strip())>1]

def check_allergens(ings, allergens):
    res={}
    for al in allergens:
        chems=ALLERGEN_MAP.get(al,[])
        found=list({i for i in ings for c in chems if c in i or i in c})
        if found: res[al]=found
    return res

def check_skin_compat(ings, skin):
    db=SKIN_TYPE_DB.get(skin,SKIN_TYPE_DB["normal"])
    good=list({g for i in ings for g in db.get("good",[]) if g in i or i in g})
    bad =list({b for i in ings for b in db.get("bad", []) if b in i or i in b})
    return {"good":good,"bad":bad}

def zs_check(ings, n=8):
    if not zs_model: return {}
    labels=["safe cosmetic ingredient","skin irritant","potential allergen","harmful chemical"]
    res={}
    for ing in ings[:n]:
        if len(ing.strip())<3: continue
        try:
            r=zs_model(ing,labels)
            lbl,sc=r["labels"][0],r["scores"][0]
            if sc>0.45 and lbl!="safe cosmetic ingredient":
                res[ing]={"label":lbl,"confidence":round(sc*100,1)}
        except: pass
    return res

def get_safety_score(unsafe, caution, good, total_ings):
    if unsafe:   base = 10
    elif caution: base = 50
    else:         base = 85
    bonus = min(len(good)*5, 15)
    return min(base + bonus, 100)

def get_ingredient_cards(ings):
    cards = []
    for ing in ings[:20]:
        for key, info in INGREDIENT_INFO.items():
            if key in ing or ing in key:
                cards.append({"name": ing.title(), **info})
                break
    return cards

# ================================================================
#  MAIN ANALYZE FUNCTION
# ================================================================

def analyze(user_text, ing_text, use_ai):
    if not user_text.strip():
        return build_error("Please tell us about your skin type and allergies."), ""
    if not ing_text.strip():
        return build_error("Please enter the ingredient list from your product."), ""

    _, tokens, lemmas = preprocessor.preprocess(user_text)

    ner_entities = []
    if ner_model:
        try: ner_entities = [r["word"] for r in ner_model(user_text)]
        except: pass

    skin_type   = detect_skin(user_text)
    allergens   = detect_allergens(user_text)
    ings        = parse_ing(ing_text)
    ml_pred     = ml_model.predict(ing_text)
    al_hits     = check_allergens(ings, allergens)
    skin_c      = check_skin_compat(ings, skin_type)
    ai_finds    = zs_check(ings) if use_ai else {}
    ing_cards   = get_ingredient_cards(ings)

    unsafe, caution, good = [], [], []

    for al, found in al_hits.items():
        unsafe.append(f"Contains <strong>{', '.join(f.title() for f in found)}</strong> — triggers your <strong>{al.upper()}</strong> allergy")

    for b in skin_c["bad"]:
        caution.append(f"<strong>{b.title()}</strong> is not recommended for <strong>{skin_type}</strong> skin")

    for g in skin_c["good"]:
        good.append(f"<strong>{g.title()}</strong> is excellent for <strong>{skin_type}</strong> skin")

    for ing, res in ai_finds.items():
        caution.append(f"AI analysis: <strong>{ing.title()}</strong> detected as <strong>{res['label']}</strong> ({res['confidence']}%)")

    if ml_pred and ml_pred.get("skin_type") and ml_pred["skin_type"] != skin_type:
        caution.append(f"Our dataset model suggests this product is best suited for <strong>{ml_pred['skin_type']}</strong> skin ({ml_pred['confidence']}% confidence)")

    score = get_safety_score(unsafe, caution, good, len(ings))

    if unsafe:
        verdict, v_cls, v_icon = "Not safe to use", "verdict-unsafe", "✗"
    elif caution:
        verdict, v_cls, v_icon = "Use with caution", "verdict-caution", "!"
    else:
        verdict, v_cls, v_icon = "Safe to use", "verdict-safe", "✓"

    icon_cls = "verdict-icon-unsafe" if unsafe else "verdict-icon-caution" if caution else "verdict-icon-safe"

    # ── Ingredient pills ─────────────────────────────────────────
    safe_set    = set(skin_c["good"])
    unsafe_set  = {i for ings_list in al_hits.values() for i in ings_list}
    caution_set = set(skin_c["bad"])

    pills = ""
    for ing in ings[:35]:
        if ing in unsafe_set:
            cls = "pill-danger"
        elif ing in caution_set:
            cls = "pill-warn"
        elif ing in safe_set:
            cls = "pill-safe"
        else:
            cls = "pill-neutral"
        pills += f'<span class="pill {cls}">{ing.title()}</span>'
    if len(ings) > 35:
        pills += f'<span class="pill pill-neutral">+{len(ings)-35} more</span>'

    # ── Alert cards ──────────────────────────────────────────────
    def make_alerts(items, item_cls, dot_cls, label_cls, label_txt):
        html = ""
        for item in items:
            html += f"""
            <div class="alert-item {item_cls}">
              <div class="alert-dot {dot_cls}">{v_icon if item_cls=='alert-danger' else ('!' if item_cls=='alert-warning' else '✓')}</div>
              <div>
                <div class="alert-label {label_cls}">{label_txt}</div>
                <div class="alert-text">{item}</div>
              </div>
            </div>"""
        return html

    alerts_html = ""
    alerts_html += make_alerts(unsafe,  "alert-danger",  "dot-danger",  "alert-label-danger",  "Allergen alert — do not use")
    alerts_html += make_alerts(caution, "alert-warning", "dot-warning", "alert-label-warning", "Caution")
    alerts_html += make_alerts(good,    "alert-success", "dot-success", "alert-label-success", "Great for your skin")
    if not unsafe and not caution and not good:
        alerts_html = "<div class='no-concerns'>No concerns found — this product looks good for your profile!</div>"

    # ── Ingredient insight cards ──────────────────────────────────
    cards_html = ""
    if ing_cards:
        cards_html = "<div class='ing-cards-grid'>"
        for card in ing_cards[:6]:
            role_cls = "role-safe" if card.get("safe_for") else "role-danger"
            cards_html += f"""
            <div class="ing-card {role_cls}">
              <div class="ing-card-name">{card['name']}</div>
              <div class="ing-card-role">{card['role']}</div>
              <div class="ing-card-benefit">{card['benefit']}</div>
            </div>"""
        cards_html += "</div>"

    html = f"""
<div class="gc-result">
  <div class="verdict-bar {v_cls}">
    <div class="verdict-icon {icon_cls}">{v_icon}</div>
    <div>
      <div class="verdict-title">{verdict}</div>
      <div class="verdict-sub">
        Skin type: <strong>{skin_type.upper()}</strong> &nbsp;&bull;&nbsp;
        Allergens: <strong>{', '.join(a.upper() for a in allergens) if allergens else 'None'}</strong>
      </div>
    </div>
  </div>

  <div class="score-row">
    <div class="score-box">
      <div class="score-num">{score}</div>
      <div class="score-label">safety score</div>
    </div>
    <div class="score-info">
      {len(unsafe)} allergen alert{'s' if len(unsafe)!=1 else ''} &nbsp;&bull;&nbsp;
      {len(caution)} caution{'s' if len(caution)!=1 else ''} &nbsp;&bull;&nbsp;
      {len(good)} beneficial ingredient{'s' if len(good)!=1 else ''} found.
      Scanned <strong>{len(ings)}</strong> ingredients in total.
    </div>
  </div>

  <div class="stats-row">
    <div class="stat-card stat-red">
      <div class="stat-num">{len(unsafe)}</div>
      <div class="stat-label">Allergen alerts</div>
    </div>
    <div class="stat-card stat-amber">
      <div class="stat-num">{len(caution)}</div>
      <div class="stat-label">Cautions</div>
    </div>
    <div class="stat-card stat-green">
      <div class="stat-num">{len(good)}</div>
      <div class="stat-label">Beneficial</div>
    </div>
  </div>

  <div class="alerts-section">
    {alerts_html}
  </div>

  <div class="ing-section">
    <div class="ing-section-label">
      All ingredients scanned &nbsp;
      <span class="legend-dot" style="background:#C0DD97;"></span> Beneficial &nbsp;
      <span class="legend-dot" style="background:#FAC775;"></span> Caution &nbsp;
      <span class="legend-dot" style="background:#F7C1C1;"></span> Allergen &nbsp;
      <span class="legend-dot" style="background:#d1d5db;"></span> Neutral
    </div>
    <div class="ing-pills">{pills}</div>
  </div>

  {f'<div class="ing-insights-section"><div class="ing-section-label">Ingredient insights</div>{cards_html}</div>' if cards_html else ''}
</div>"""

    nlp_md = f"""### NLP Processing Steps

**Module 1 — Tokenization (NLTK):**
`{tokens[:10]}`

**Module 2 — Lemmatization (NLTK):**
`{lemmas[:10]}`

**Module 4 — NER (BERT dslim/bert-base-NER):**
`{ner_entities if ner_entities else 'No named entities found'}`

**Module 6 — Skin Type Detected:** `{skin_type.upper()}`

**Module 6 — Allergens Detected:** `{allergens}`

**Module 6 — RandomForest ML Prediction (trained on dataset):**
`{ml_pred if ml_pred else 'Dataset not loaded'}`

**Module 6 — Zero-Shot Classification (BART):**
`{ai_finds if ai_finds else 'Not enabled — check the AI checkbox'}`

**Safety Score:** `{score}/100`
"""
    return html, nlp_md

def build_error(msg):
    return f"""<div class="gc-error"><strong>⚠</strong> {msg}</div>""", ""

# ================================================================
#  PAGE SWITCHING
# ================================================================

def show_analyze():
    return gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)

def show_dataset():
    return gr.update(visible=False), gr.update(visible=True), gr.update(visible=False)

def show_how():
    return gr.update(visible=False), gr.update(visible=False), gr.update(visible=True)

# ================================================================
#  EXAMPLE DATA
# ================================================================

EX_USER = [
    "I have oily skin and acne prone, I am allergic to peanuts",
    "My skin is dry and sensitive, I have gluten allergy",
    "I have combination skin, I am allergic to soy and dairy",
    "My skin is sensitive, I am allergic to fragrance and paraben",
    "I have normal skin and no allergies",
]
EX_ING = [
    "Water, Glycerin, Niacinamide, Arachis Oil, Dimethicone, Phenoxyethanol, Carbomer, Sodium Hyaluronate, Citric Acid",
    "Aqua, Shea Butter, Hyaluronic Acid, Wheat Germ Oil, Ceramides, Panthenol, Glycerin, Bisabolol, Allantoin",
    "Water, Aloe Vera, Chamomile Extract, Fragrance, Allantoin, Centella Asiatica, Zinc Oxide, Glycine Soja, Niacinamide",
    "Aqua, Ceramides, Bisabolol, Centella Asiatica, Methylparaben, Niacinamide, Panthenol, Fragrance, Allantoin",
    "Water, Hyaluronic Acid, Niacinamide, Vitamin C, Glycerin, Ceramides, Peptides, Tocopherol, Aloe Vera",
]

# ================================================================
#  DATASET STATUS
# ================================================================

if dataset_ok:
    DATASET_PILL = f"""
<div class="gc-status-pill gc-status-active">
  <span class="gc-status-dot"></span>
  ML Model Active — {len(ml_model.products_df)} products trained
  {f'&nbsp;&bull;&nbsp; Accuracy {ml_model.accuracy}%' if ml_model.accuracy else ''}
</div>"""
else:
    DATASET_PILL = """
<div class="gc-status-pill gc-status-warn">
  <span class="gc-status-dot gc-status-dot-warn"></span>
  Dataset not found — place cosmetic_final_bhuvaneshwari.csv here and restart
</div>"""

# ================================================================
#  HTML FRAGMENTS
# ================================================================

HEADER_HTML = """
<div class="gc-header">
  <div class="gc-header-inner">
    <div class="gc-logo-group">
      <div class="gc-logo-icon">💄</div>
      <div>
        <div class="gc-logo-title">GlowCheck</div>
        <div class="gc-logo-sub">AI-Powered Beauty Safety Analyzer</div>
      </div>
    </div>
    <div class="gc-badges">
      <span class="gc-badge gc-badge-pink">BERT NER</span>
      <span class="gc-badge gc-badge-purple">BART AI</span>
      <span class="gc-badge gc-badge-green">ML Model</span>
      <span class="gc-badge gc-badge-amber">Rule Engine</span>
    </div>
  </div>
  <div class="gc-header-tagline">
    Read the <strong>chemical ingredients</strong> from the back of any beauty product
    and instantly know if it is <strong style="color:#27500A;">safe</strong> for your skin type and allergies.
  </div>
</div>
"""

FOOTER_HTML = """
<div class="gc-footer">
  <div class="gc-footer-title">GlowCheck</div>
  <div class="gc-footer-sub">
    NLP Project &nbsp;&bull;&nbsp; Module 6 — Pretrained Transformers
    &nbsp;&bull;&nbsp; BERT + BART + RandomForest + NLTK
  </div>
</div>
"""

HOW_HTML = """
<div class="gc-how">
  <div class="how-grid">
    <div class="how-card how-accent-pink">
      <div class="how-card-icon">🧠</div>
      <div class="how-card-title">BERT NER</div>
      <div class="how-card-body">Reads your input text and extracts skin type and allergy names using Named Entity Recognition.</div>
      <div class="how-card-sub">Model: dslim/bert-base-NER — HuggingFace</div>
    </div>
    <div class="how-card how-accent-purple">
      <div class="how-card-icon">🤖</div>
      <div class="how-card-title">BART Zero-Shot</div>
      <div class="how-card-body">Classifies each ingredient as safe, irritant, or allergen without needing special training data.</div>
      <div class="how-card-sub">Model: facebook/bart-large-mnli — Meta AI</div>
    </div>
    <div class="how-card how-accent-green">
      <div class="how-card-icon">📊</div>
      <div class="how-card-title">Random Forest ML</div>
      <div class="how-card-body">Trained at startup on your cosmetic dataset. Predicts which skin type a product is best suited for.</div>
      <div class="how-card-sub">TF-IDF ingredient vectors — scikit-learn</div>
    </div>
    <div class="how-card how-accent-amber">
      <div class="how-card-icon">📋</div>
      <div class="how-card-title">Rule-Based Engine</div>
      <div class="how-card-body">Maps allergen common names to chemical ingredient names and flags exact matches in the ingredient list.</div>
      <div class="how-card-sub">15 allergen families — NLTK + Python</div>
    </div>
  </div>

  <div class="how-modules-card">
    <div class="how-modules-title">NLP modules covered</div>
    <div class="module-grid">
      <div class="module-chip mc-pink"><div class="mc-num">Module 1</div><div class="mc-name">Tokenization</div></div>
      <div class="module-chip mc-purple"><div class="mc-num">Module 2</div><div class="mc-name">Lemmatization</div></div>
      <div class="module-chip mc-blue"><div class="mc-num">Module 3</div><div class="mc-name">WordNet / Allergen map</div></div>
      <div class="module-chip mc-teal"><div class="mc-num">Module 4</div><div class="mc-name">NER — BERT</div></div>
      <div class="module-chip mc-green"><div class="mc-num">Module 5</div><div class="mc-name">TF-IDF embeddings</div></div>
      <div class="module-chip mc-amber"><div class="mc-num">Module 6</div><div class="mc-name">BERT + BART transformers</div></div>
    </div>
  </div>
</div>
"""

# ================================================================
#  CSS
# ================================================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }
* { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important; }

.gradio-container {
  max-width: 1120px !important;
  margin: 0 auto !important;
  padding: 0 16px 40px !important;
  background: transparent !important;
}

body, .gradio-container, .main {
  background: #f5f0f7 !important;
  min-height: 100vh;
}

footer, .svelte-1ipelgc { display: none !important; }

/* ── HEADER ── */
.gc-header {
  background: white;
  border: 0.5px solid #e5d6ed;
  border-radius: 16px;
  margin-bottom: 12px;
  overflow: hidden;
}
.gc-header-inner {
  padding: 22px 28px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 14px;
}
.gc-logo-group { display: flex; align-items: center; gap: 14px; }
.gc-logo-icon {
  width: 48px; height: 48px;
  border-radius: 12px;
  background: #D4537E;
  display: flex; align-items: center; justify-content: center;
  font-size: 22px; flex-shrink: 0;
}
.gc-logo-title {
  font-size: 22px; font-weight: 700;
  color: #D4537E;
  line-height: 1.1;
}
.gc-logo-sub { font-size: 12px; color: #888; font-weight: 400; margin-top: 2px; }
.gc-badges { display: flex; gap: 6px; flex-wrap: wrap; }
.gc-badge {
  border-radius: 20px; padding: 5px 12px;
  font-size: 11px; font-weight: 600;
  border: 0.5px solid transparent;
}
.gc-badge-pink   { background: #FBEAF0; color: #993556; border-color: #F4C0D1; }
.gc-badge-purple { background: #EEEDFE; color: #3C3489; border-color: #AFA9EC; }
.gc-badge-green  { background: #EAF3DE; color: #3B6D11; border-color: #C0DD97; }
.gc-badge-amber  { background: #FAEEDA; color: #854F0B; border-color: #FAC775; }
.gc-header-tagline {
  background: #fdf6f9;
  border-top: 0.5px solid #f0e0eb;
  padding: 12px 28px;
  font-size: 13px; color: #777; text-align: center;
}

/* ── STATUS PILL ── */
.gc-status-pill {
  display: flex; align-items: center; justify-content: center;
  gap: 8px; margin-bottom: 12px;
  padding: 8px 18px; border-radius: 20px;
  font-size: 13px; font-weight: 500;
  border: 0.5px solid transparent;
  width: fit-content; margin-left: auto; margin-right: auto;
}
.gc-status-active { background: #EAF3DE; color: #27500A; border-color: #C0DD97; }
.gc-status-warn   { background: #FAEEDA; color: #633806; border-color: #FAC775; }
.gc-status-dot {
  width: 8px; height: 8px; border-radius: 50%; background: #639922;
}
.gc-status-dot-warn { background: #BA7517; }

/* ── NAVBAR ── */
.gc-navbar {
  background: white !important;
  border: 0.5px solid #e5d6ed !important;
  border-radius: 16px !important;
  display: flex !important;
  margin-bottom: 14px !important;
  overflow: hidden !important;
  padding: 0 !important;
}
.nav-btn button {
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  color: #888 !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  padding: 14px 22px !important;
  cursor: pointer !important;
  transition: all 0.15s !important;
  white-space: nowrap !important;
  box-shadow: none !important;
  min-height: 0 !important;
}
.nav-btn button:hover {
  color: #D4537E !important;
  background: #fdf6f9 !important;
}
.nav-btn-active button {
  color: #D4537E !important;
  border-bottom: 2px solid #D4537E !important;
  font-weight: 600 !important;
}

/* ── PANELS / CARDS ── */
.block, .form {
  background: white !important;
  border: 0.5px solid #e5d6ed !important;
  border-radius: 14px !important;
  box-shadow: none !important;
}

/* ── FORM ELEMENTS ── */
label {
  font-size: 12px !important;
  font-weight: 600 !important;
  color: #666 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.5px !important;
}
textarea, input[type="text"] {
  border-radius: 10px !important;
  border: 0.5px solid #d8c5e0 !important;
  font-size: 14px !important;
  color: #333 !important;
  background: #fdfcfe !important;
}
textarea:focus, input[type="text"]:focus {
  border-color: #D4537E !important;
  box-shadow: 0 0 0 3px #FBEAF0 !important;
  outline: none !important;
}
input[type="checkbox"]:checked { accent-color: #D4537E !important; }
.accordion { border: 0.5px solid #e5d6ed !important; border-radius: 12px !important; background: white !important; }

/* ── ANALYZE BUTTON ── */
.analyze-btn button {
  background: #D4537E !important;
  border: none !important;
  color: white !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  border-radius: 10px !important;
  min-height: 48px !important;
  letter-spacing: 0.3px !important;
  box-shadow: none !important;
  transition: background 0.15s !important;
}
.analyze-btn button:hover { background: #993556 !important; }

/* ── EXAMPLE BUTTONS ── */
.ex-btn button {
  border-radius: 20px !important;
  font-size: 12px !important;
  background: #fdf6f9 !important;
  border: 0.5px solid #F4C0D1 !important;
  color: #993556 !important;
  font-weight: 500 !important;
  padding: 6px 14px !important;
  min-height: 0 !important;
  box-shadow: none !important;
}
.ex-btn button:hover {
  background: #FBEAF0 !important;
  border-color: #D4537E !important;
}

/* ── HOW-TO BOX ── */
.gc-howto {
  background: #fdf6f9;
  border: 0.5px solid #F4C0D1;
  border-radius: 10px;
  padding: 14px 18px;
  margin-bottom: 14px;
  font-size: 13px; color: #555; line-height: 2;
}
.gc-howto-title {
  font-size: 11px; font-weight: 700; color: #993556;
  text-transform: uppercase; letter-spacing: 0.7px;
  margin-bottom: 8px;
}

/* ── RESULT EMPTY STATE ── */
.gc-result-empty {
  text-align: center; padding: 60px 20px;
  border: 1.5px dashed #f0d0e0;
  border-radius: 12px; color: #ccc;
}
.gc-result-empty-icon { font-size: 42px; margin-bottom: 14px; }
.gc-result-empty-title { font-size: 15px; font-weight: 500; color: #bbb; margin-bottom: 6px; }
.gc-result-empty-sub   { font-size: 13px; color: #ccc; }

/* ── RESULT COMPONENTS ── */
.gc-result { font-family: 'Inter', sans-serif; }

.verdict-bar {
  border-radius: 10px; padding: 14px 18px;
  margin-bottom: 12px;
  display: flex; align-items: center; gap: 14px;
}
.verdict-safe    { background: #EAF3DE; border: 0.5px solid #C0DD97; }
.verdict-caution { background: #FAEEDA; border: 0.5px solid #FAC775; }
.verdict-unsafe  { background: #FCEBEB; border: 0.5px solid #F7C1C1; }

.verdict-icon {
  width: 40px; height: 40px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 17px; font-weight: 700; flex-shrink: 0;
}
.verdict-icon-safe    { background: #C0DD97; color: #27500A; }
.verdict-icon-caution { background: #FAC775; color: #633806; }
.verdict-icon-unsafe  { background: #F7C1C1; color: #501313; }
.verdict-title { font-size: 16px; font-weight: 600; color: #222; }
.verdict-sub   { font-size: 12px; color: #555; margin-top: 3px; }

.score-row {
  display: flex; align-items: center; gap: 16px;
  background: #fafafa; border-radius: 10px;
  padding: 12px 16px; margin-bottom: 12px;
  border: 0.5px solid #eeeeee;
}
.score-box { text-align: center; flex-shrink: 0; }
.score-num   { font-size: 28px; font-weight: 700; color: #333; line-height: 1; }
.score-label { font-size: 11px; color: #999; margin-top: 3px; }
.score-info  { font-size: 13px; color: #555; line-height: 1.6; }

.stats-row {
  display: grid; grid-template-columns: repeat(3,1fr);
  gap: 10px; margin-bottom: 14px;
}
.stat-card {
  background: #fafafa; border-radius: 10px;
  padding: 10px 14px; text-align: center;
  border: 0.5px solid #eeeeee;
}
.stat-num   { font-size: 22px; font-weight: 700; margin-bottom: 2px; }
.stat-label { font-size: 11px; color: #888; }
.stat-red   .stat-num { color: #E24B4A; }
.stat-amber .stat-num { color: #BA7517; }
.stat-green .stat-num { color: #3B6D11; }

.alert-item {
  display: flex; gap: 10px; padding: 11px 14px;
  border-radius: 0 10px 10px 0;
  margin-bottom: 8px; align-items: flex-start;
}
.alert-danger  { background: #FCEBEB; border: 0.5px solid #F7C1C1; border-left: 3px solid #E24B4A; }
.alert-warning { background: #FAEEDA; border: 0.5px solid #FAC775; border-left: 3px solid #BA7517; }
.alert-success { background: #EAF3DE; border: 0.5px solid #C0DD97; border-left: 3px solid #3B6D11; }

.alert-dot {
  width: 22px; height: 22px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 11px; font-weight: 700; flex-shrink: 0; margin-top: 1px;
}
.dot-danger  { background: #E24B4A; color: white; }
.dot-warning { background: #BA7517; color: white; }
.dot-success { background: #3B6D11; color: white; }

.alert-label {
  font-size: 10px; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 3px;
}
.alert-label-danger  { color: #A32D2D; }
.alert-label-warning { color: #854F0B; }
.alert-label-success { color: #27500A; }
.alert-text { font-size: 13px; color: #333; line-height: 1.5; }

.no-concerns {
  text-align: center; padding: 14px; font-size: 13px; color: #888;
  background: #fafafa; border-radius: 10px; border: 0.5px solid #eeeeee;
}

.ing-section, .ing-insights-section { margin-top: 14px; }
.ing-section-label {
  font-size: 11px; font-weight: 700; color: #bbb;
  text-transform: uppercase; letter-spacing: 0.7px;
  margin-bottom: 8px; display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
}
.legend-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; }
.ing-pills  { line-height: 2.4; }

.pill {
  display: inline-block; border-radius: 20px;
  padding: 3px 10px; font-size: 12px; margin: 2px; font-weight: 500;
}
.pill-safe    { background: #EAF3DE; color: #27500A; }
.pill-warn    { background: #FAEEDA; color: #633806; }
.pill-danger  { background: #FCEBEB; color: #501313; }
.pill-neutral { background: #f3f4f6; color: #555; }

.ing-cards-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 8px; margin-top: 8px;
}
.ing-card {
  background: white; border: 0.5px solid #eeeeee;
  border-radius: 10px; padding: 10px 12px;
}
.role-safe   { border-left: 3px solid #3B6D11; }
.role-danger { border-left: 3px solid #E24B4A; }
.ing-card-name    { font-size: 12px; font-weight: 700; color: #333; margin-bottom: 2px; }
.ing-card-role    { font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: #888; margin-bottom: 4px; }
.ing-card-benefit { font-size: 11px; color: #666; line-height: 1.5; }

.gc-error {
  background: #FCEBEB; border-left: 3px solid #E24B4A;
  border-radius: 0 10px 10px 0; padding: 14px 18px;
  font-size: 14px; color: #A32D2D;
}

/* ── HOW IT WORKS PAGE ── */
.gc-how { padding: 4px 0; }
.how-grid {
  display: grid; grid-template-columns: 1fr 1fr;
  gap: 12px; margin-bottom: 14px;
}
.how-card {
  background: white; border: 0.5px solid #e5d6ed;
  border-radius: 14px; padding: 18px 20px;
}
.how-accent-pink   { border-top: 2px solid #D4537E; }
.how-accent-purple { border-top: 2px solid #7F77DD; }
.how-accent-green  { border-top: 2px solid #639922; }
.how-accent-amber  { border-top: 2px solid #BA7517; }
.how-card-icon  { font-size: 22px; margin-bottom: 10px; }
.how-card-title { font-size: 14px; font-weight: 600; color: #222; margin-bottom: 6px; }
.how-card-body  { font-size: 13px; color: #555; line-height: 1.7; }
.how-card-sub   { font-size: 11px; color: #999; margin-top: 6px; }

.how-modules-card {
  background: white; border: 0.5px solid #e5d6ed;
  border-radius: 14px; padding: 18px 20px;
}
.how-modules-title { font-size: 14px; font-weight: 600; color: #222; margin-bottom: 14px; }
.module-grid {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;
}
.module-chip { border-radius: 10px; padding: 10px 14px; }
.mc-pink   { background: #FBEAF0; border: 0.5px solid #F4C0D1; }
.mc-purple { background: #EEEDFE; border: 0.5px solid #AFA9EC; }
.mc-blue   { background: #E6F1FB; border: 0.5px solid #B5D4F4; }
.mc-teal   { background: #E1F5EE; border: 0.5px solid #9FE1CB; }
.mc-green  { background: #EAF3DE; border: 0.5px solid #C0DD97; }
.mc-amber  { background: #FAEEDA; border: 0.5px solid #FAC775; }
.mc-num  { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.7px; margin-bottom: 4px; }
.mc-pink   .mc-num { color: #993556; }
.mc-purple .mc-num { color: #3C3489; }
.mc-blue   .mc-num { color: #0C447C; }
.mc-teal   .mc-num { color: #085041; }
.mc-green  .mc-num { color: #27500A; }
.mc-amber  .mc-num { color: #633806; }
.mc-name { font-size: 13px; color: #333; }

/* ── FOOTER ── */
.gc-footer {
  text-align: center; margin-top: 14px; padding: 18px;
  background: white; border-radius: 14px;
  border: 0.5px solid #e5d6ed;
}
.gc-footer-title { font-size: 14px; font-weight: 700; color: #D4537E; margin-bottom: 4px; }
.gc-footer-sub   { font-size: 12px; color: #bbb; }

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #fce4ec; border-radius: 10px; }
::-webkit-scrollbar-thumb { background: #D4537E; border-radius: 10px; }
"""

# ================================================================
#  GRADIO UI
# ================================================================

with gr.Blocks(css=CSS, title="GlowCheck — Beauty Safety Analyzer") as demo:

    gr.HTML(HEADER_HTML)
    gr.HTML(DATASET_PILL)

    # ── NAVIGATION BAR ───────────────────────────────────────────
    with gr.Row(elem_classes="gc-navbar"):
        nav_analyze = gr.Button("🧪  Analyze Product",     elem_classes="nav-btn nav-btn-active")
        nav_dataset = gr.Button("📦  Search from Dataset", elem_classes="nav-btn")
        nav_how     = gr.Button("📖  How It Works",        elem_classes="nav-btn")

    # ================================================================
    # PAGE 1 — ANALYZE PRODUCT
    # ================================================================
    with gr.Column(visible=True) as page_analyze:
        with gr.Row(equal_height=False):

            # LEFT COLUMN
            with gr.Column(scale=5, min_width=300):
                gr.HTML("""
                <div class="gc-howto">
                  <div class="gc-howto-title">How to use</div>
                  <strong>Step 1</strong> — Describe your skin type and any allergies<br>
                  <strong>Step 2</strong> — Copy ingredients from the back of your product<br>
                  <strong>Step 3</strong> — Click the button and get your result
                </div>""")

                user_in = gr.Textbox(
                    label="Your skin type & allergies",
                    placeholder="I have oily skin and acne prone, I am allergic to peanuts",
                    lines=4,
                )
                ing_in = gr.Textbox(
                    label="Chemical ingredients  (copy from product label)",
                    placeholder="Water, Glycerin, Niacinamide, Arachis Oil, Dimethicone...",
                    lines=7,
                )
                ai_cb = gr.Checkbox(
                    label="Enable AI Zero-Shot Analysis (BART — slower, more thorough)",
                    value=False,
                )
                btn = gr.Button("🔍  Check Product Safety", variant="primary", elem_classes="analyze-btn")

                gr.HTML("""<div style="margin-top:16px; margin-bottom:6px; font-size:11px;
                                       font-weight:700; color:#bbb; text-transform:uppercase;
                                       letter-spacing:0.7px;">Try an example</div>""")
                with gr.Row():
                    b1 = gr.Button("🥜 Peanut+Oily",  size="sm", elem_classes="ex-btn")
                    b2 = gr.Button("🌾 Gluten+Dry",   size="sm", elem_classes="ex-btn")
                    b3 = gr.Button("🌸 Fragrance",    size="sm", elem_classes="ex-btn")
                    b4 = gr.Button("🧴 Paraben",      size="sm", elem_classes="ex-btn")
                    b5 = gr.Button("🙂 Normal",       size="sm", elem_classes="ex-btn")

            # RIGHT COLUMN
            with gr.Column(scale=6, min_width=300):
                result_out = gr.HTML(value="""
                <div class="gc-result-empty">
                  <div class="gc-result-empty-icon">✨</div>
                  <div class="gc-result-empty-title">Your safety analysis will appear here</div>
                  <div class="gc-result-empty-sub">Enter your details and click "Check Product Safety"</div>
                </div>""")
                with gr.Accordion("🔬  NLP Processing Details (Modules 1–6)", open=False):
                    nlp_out = gr.Markdown("*Click Analyze to see processing steps...*")

    # ================================================================
    # PAGE 2 — DATASET SEARCH
    # ================================================================
    with gr.Column(visible=False) as page_dataset:
        if dataset_ok:
            gr.HTML("""
            <div style="background:#EAF3DE; border:0.5px solid #C0DD97; border-radius:10px;
                        padding:12px 18px; margin-bottom:14px; font-size:13px; color:#27500A;">
              <strong>Dataset loaded!</strong> Select any product below — ingredients auto-fill automatically.
            </div>""")
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    prod_dd = gr.Dropdown(
                        label="Select a product from your dataset",
                        choices=ml_model.product_names,
                        value=None, interactive=True,
                    )
                    user_in_ds = gr.Textbox(
                        label="Your skin type & allergies",
                        placeholder="e.g. I have oily skin and I am allergic to peanuts",
                        lines=3,
                    )
                    ing_in_ds = gr.Textbox(
                        label="Ingredients  (auto-filled from dataset)",
                        placeholder="Select a product above to auto-fill...",
                        lines=5,
                    )
                    ai_ds  = gr.Checkbox(label="Enable AI Zero-Shot Analysis", value=False)
                    btn_ds = gr.Button("🔍  Check Product Safety", variant="primary", elem_classes="analyze-btn")
                with gr.Column(scale=6):
                    result_ds = gr.HTML(value="""
                    <div class="gc-result-empty">
                      <div class="gc-result-empty-icon">📦</div>
                      <div class="gc-result-empty-title">Select a product from the dropdown</div>
                      <div class="gc-result-empty-sub">Ingredients auto-fill and analysis appears here</div>
                    </div>""")
                    with gr.Accordion("🔬  NLP Steps", open=False):
                        nlp_ds = gr.Markdown("*Details will appear here...*")
        else:
            gr.HTML("""
            <div class="gc-result-empty" style="background:white; border:1.5px dashed #e5d6ed; border-radius:14px; padding:60px 30px;">
              <div class="gc-result-empty-icon">📂</div>
              <div class="gc-result-empty-title">Dataset not loaded</div>
              <div class="gc-result-empty-sub">
                Place <strong>cosmetic_final_bhuvaneshwari.csv</strong> in the same folder as app.py and restart.
              </div>
            </div>""")
            prod_dd    = gr.Dropdown(choices=[], visible=False)
            user_in_ds = gr.Textbox(visible=False)
            ing_in_ds  = gr.Textbox(visible=False)
            ai_ds      = gr.Checkbox(visible=False)
            btn_ds     = gr.Button(visible=False)
            result_ds  = gr.HTML(visible=False)
            nlp_ds     = gr.Markdown(visible=False)

    # ================================================================
    # PAGE 3 — HOW IT WORKS
    # ================================================================
    with gr.Column(visible=False) as page_how:
        gr.HTML(HOW_HTML)

    gr.HTML(FOOTER_HTML)

    # ================================================================
    #  EVENTS
    # ================================================================

    all_pages = [page_analyze, page_dataset, page_how]
    nav_analyze.click(fn=show_analyze, outputs=all_pages)
    nav_dataset.click(fn=show_dataset, outputs=all_pages)
    nav_how    .click(fn=show_how,     outputs=all_pages)

    btn.click(fn=analyze, inputs=[user_in, ing_in, ai_cb], outputs=[result_out, nlp_out])

    b1.click(fn=lambda:(EX_USER[0],EX_ING[0]), outputs=[user_in, ing_in])
    b2.click(fn=lambda:(EX_USER[1],EX_ING[1]), outputs=[user_in, ing_in])
    b3.click(fn=lambda:(EX_USER[2],EX_ING[2]), outputs=[user_in, ing_in])
    b4.click(fn=lambda:(EX_USER[3],EX_ING[3]), outputs=[user_in, ing_in])
    b5.click(fn=lambda:(EX_USER[4],EX_ING[4]), outputs=[user_in, ing_in])

    if dataset_ok:
        prod_dd.change(fn=ml_model.get_ingredients, inputs=[prod_dd], outputs=[ing_in_ds])
        btn_ds.click(fn=analyze, inputs=[user_in_ds, ing_in_ds, ai_ds], outputs=[result_ds, nlp_ds])

# ================================================================
if __name__ == "__main__":
    print(f"\n  GlowCheck is ready at: http://localhost:7860\n")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, show_error=True)