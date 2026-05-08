import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import random, os, time

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(page_title="SnackSync", layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────────────────
#  GLOBAL CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@300;400;600;700&family=DM+Sans:wght@300;400;500&display=swap');
:root{--bg:#09090e;--surface:#111118;--accent:#c8a96e;--accent2:#7b6cad;
      --text:#e8e4dc;--muted:#6e6b63;--border:rgba(255,255,255,0.07);--success:#6ab090;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background:var(--bg)!important;color:var(--text)!important;}
#MainMenu,footer,header{visibility:hidden;}.stDeployButton{display:none;}
.stApp{background:var(--bg)!important;
  background-image:radial-gradient(ellipse 70% 45% at 15% -5%,rgba(123,108,173,.13) 0%,transparent 60%),
                   radial-gradient(ellipse 55% 35% at 85% 105%,rgba(200,169,110,.09) 0%,transparent 60%);}
section[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border);}
h1,h2,h3,h4{font-family:'Cormorant Garamond',serif!important;letter-spacing:.02em;}
.snack-hero{text-align:center;padding:3rem 1rem 1.8rem;}
.snack-hero::after{content:'';display:block;width:72px;height:1px;
  background:linear-gradient(90deg,transparent,var(--accent),transparent);margin:1.4rem auto 0;}
.snack-title{font-family:'Cormorant Garamond',serif;font-size:clamp(3rem,7vw,5.5rem);font-weight:700;
  letter-spacing:.14em;text-transform:uppercase;
  background:linear-gradient(135deg,var(--accent) 0%,#ede0c4 48%,var(--accent2) 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;line-height:1;margin:0;}
.snack-subtitle{font-size:.78rem;font-weight:300;letter-spacing:.38em;text-transform:uppercase;
  color:var(--muted);margin-top:.7rem;}
.sec-label{font-size:.68rem;font-weight:500;letter-spacing:.28em;text-transform:uppercase;color:var(--accent);
  padding:.3rem .75rem;border-left:2px solid var(--accent);margin-bottom:1rem;display:inline-block;}
.sb-stat{background:rgba(255,255,255,0.03);border:1px solid var(--border);border-radius:12px;
  padding:.9rem;margin:.45rem 0;text-align:center;}
.sb-val{font-family:'Cormorant Garamond',serif;font-size:2rem;font-weight:600;color:var(--accent);display:block;}
.sb-lbl{font-size:.65rem;letter-spacing:.22em;text-transform:uppercase;color:var(--muted);}
.stSelectbox>div>div,.stRadio>div{background:rgba(255,255,255,0.03)!important;
  border-color:var(--border)!important;border-radius:10px!important;}
.stSelectbox label,.stRadio label,.stTextInput label{font-size:.72rem!important;
  letter-spacing:.1em!important;color:var(--muted)!important;text-transform:uppercase!important;font-weight:500!important;}
.stTextInput>div>input{background:rgba(255,255,255,0.03)!important;border:1px solid var(--border)!important;
  border-radius:10px!important;color:var(--text)!important;}
.stTextInput>div>input:focus{border-color:var(--accent)!important;box-shadow:0 0 0 2px rgba(200,169,110,.12)!important;}
.stButton>button{width:100%;background:linear-gradient(135deg,#c8a96e 0%,#a8894e 100%)!important;
  color:#08080d!important;border:none!important;border-radius:10px!important;padding:.85rem 2rem!important;
  font-family:'DM Sans',sans-serif!important;font-size:.75rem!important;font-weight:600!important;
  letter-spacing:.28em!important;text-transform:uppercase!important;
  box-shadow:0 4px 20px rgba(200,169,110,.22)!important;transition:all .25s ease!important;}
.stButton>button:hover{transform:translateY(-1px)!important;box-shadow:0 8px 32px rgba(200,169,110,.35)!important;}
.stSpinner>div{border-top-color:var(--accent)!important;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  EXACT VALUES FROM REAL CSV
# ─────────────────────────────────────────
EXACT_OPTIONS = {
    "Age Group":                                          ["18-25","26-35","Above 35","Below 18"],
    "Gender":                                             ["Female","Male"],
    "How many meals do you eat per day?":                 ["1","2","3","More than 3"],
    "What do you usually eat when you feel HAPPY?":       ["Homemade food","I don't eat","Junk food","Snacks","Sweets"],
    "What do you usually eat when you feel SAD?":         ["Homemade food","I don't eat","Junk food","Snacks","Sweets"],
    "What do you usually eat when you feel BORED?":       ["Homemade food","I don't eat","Junk food","Snacks","Sweets"],
    "Do you get food cravings based on your mood?":       ["No","Yes"],
    "What type of food do you crave the most?":           ["Drinks","Fast food","Salty","Spicy","Sweet"],
    "When do you get cravings the most?":                 ["Afternoon","Evening","Morning","Night"],
    "How strong are your cravings?":                      ["Very low","low","medium","strong","very strong"],
    "Do you eat more when stressed?":                     ["No","Sometimes","Yes"],
    "Do you eat even when you are not hungry?":           ["No","Sometimes","Yes"],
}
FEATURE_COLS = list(EXACT_OPTIONS.keys())
TARGET_COL   = "After eating your favorite food, how do you feel?"

# ─────────────────────────────────────────
#  DATA LOAD & MODEL TRAINING
# ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_and_train():
    csv_path = "food_mood.csv"
    if not os.path.exists(csv_path):
        st.error("food_mood.csv not found. Place it in the same folder as app.py.")
        st.stop()
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    for drop_col in ["NAME","Timestamp","Name","name","timestamp"]:
        if drop_col in df.columns:
            df.drop(columns=[drop_col], inplace=True)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    encoders = {}
    df_enc = df.copy()
    for col in df_enc.columns:
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col].astype(str))
        encoders[col] = le
    X = df_enc[FEATURE_COLS]
    y = df_enc[TARGET_COL]
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    clf = DecisionTreeClassifier(max_depth=8,min_samples_split=3,random_state=42)
    clf.fit(X_train,y_train)
    acc = accuracy_score(y_test,clf.predict(X_test))
    return clf, encoders, acc, df

model, encoders, accuracy, df = load_and_train()

# ─────────────────────────────────────────
#  SUGGESTION ENGINE  (real CSV outcome values: better / much better / worst)
# ─────────────────────────────────────────
SUGGESTIONS = {
    "better": {
        "Sweet":     [
            ("Jaggery & Sesame Laddoo",
             "Traditional jaggery raises blood iron and magnesium — mood-supportive minerals that reinforce your 'better' state without a sugar spike."),
            ("Banana Oat Smoothie",
             "Potassium and B6 in banana amplify serotonin synthesis; oats provide slow-burn carbs so the good feeling lasts longer."),
            ("Dates with Almond Butter",
             "Natural fructose with healthy fat sustains dopamine support — far gentler on blood sugar than refined sweets.")],
        "Spicy":     [
            ("Rasam with Steamed Rice",
             "Pepper and tamarind in rasam are anti-inflammatory. Capsaicin extends the endorphin lift your mood is already riding."),
            ("Ginger Lemon Herbal Tea",
             "Gingerol reduces cortisol residue after a mood improvement episode, keeping you on the upswing."),
            ("Spiced Roasted Chana",
             "High protein and capsaicin thermogenesis — energising without being heavy, ideal when you are already feeling better.")],
        "Salty":     [
            ("Sundal (Boiled Chickpeas with Coconut)",
             "A traditional high-fibre protein snack that sustains your improved mood through stable blood sugar."),
            ("Poha with Peanuts",
             "Iron-rich and low-GI; healthy fat in peanuts prolongs satiety and supports dopaminergic pathways."),
            ("Makhana with Rock Salt",
             "Low calorie and high magnesium — a grounding snack that complements your positive emotional baseline.")],
        "Fast food": [
            ("Whole-Wheat Wrap with Vegetables",
             "Satisfies the fast-food texture craving while delivering fibre and B-vitamins that maintain energy."),
            ("Baked Samosa with Mint Chutney",
             "Crunch and flavour without the deep-fry cortisol spike — keeps you in the 'better' zone."),
            ("Grilled Corn on the Cob",
             "Resistant starch feeds gut microbiome; a healthy gut directly supports continued positive mood.")],
        "Drinks":    [
            ("Kokum Sharbat",
             "Hydroxycitric acid in kokum reduces inflammation and supports digestion — a natural mood stabiliser."),
            ("Buttermilk with Cumin and Curry Leaf",
             "Probiotics reinforce the gut-brain axis; cumin reduces cortisol accumulation in the gut."),
            ("Fresh Tender Coconut Water",
             "Electrolytes replenish minerals used during emotional processing, consolidating your mood improvement.")],
        "default":   [
            ("Steamed Idli with Sambar",
             "Fermented batter supplies probiotics; lentil sambar adds tryptophan — both support sustained serotonin production."),
            ("Mixed Fruit Salad with Chaat Masala",
             "Vitamin C and antioxidants from fresh fruit reinforce your body's mood-supporting neurochemistry."),
            ("Oats Upma with Vegetables",
             "Beta-glucan in oats stabilises blood glucose, preventing the energy dip that could drag down your improved mood.")],
    },
    "much better": {
        "Sweet":     [
            ("Dark Chocolate Square (70%+)",
             "Flavanols boost nitric oxide and serotonin. One or two squares is the clinical sweet spot for mood elevation without rebound guilt."),
            ("Fruit & Nut Chikki",
             "Natural sugars with omega-3 from nuts keep the 'much better' high sustainable — no crash, no regret."),
            ("Warm Saffron Milk",
             "Crocin in saffron is linked to elevated dopamine and serotonin — a culturally familiar, science-backed indulgence for peak mood.")],
        "Spicy":     [
            ("Masala Chai with Ginger and Cardamom",
             "Cardamom enhances mood via GABA modulation; ginger clears inflammatory load — perfect for sustaining your elevated state."),
            ("Pepper Mutton Soup",
             "Piperine increases brain bioavailability of nutrients. Protein rebuilds neurotransmitter reserves during intense positive emotion."),
            ("Spiced Pumpkin Seeds",
             "Tryptophan-dense; the spice adds sensory pleasure without significant caloric cost.")],
        "Salty":     [
            ("Avial with Steamed Rice",
             "Rich in diverse phytonutrients and coconut's medium-chain fats — supports brain cell membrane health during peak mood."),
            ("Paneer Tikka (Baked)",
             "High-protein; leucine in paneer supports neurotransmitter synthesis simultaneously with muscle."),
            ("Roasted Peanuts with Jaggery",
             "The magnesium-iron duo repairs any nutritional debt accumulated during high-emotion episodes.")],
        "Fast food": [
            ("Masala Dosa with Coconut Chutney",
             "Fermented batter supplies probiotics; potato filling provides resistant starch — comfort food that genuinely supports the brain."),
            ("Egg Bhurji on Multigrain Toast",
             "Complete protein and B12 from egg amplify the neurochemical basis of your 'much better' state."),
            ("Portioned Chole with Whole-Grain Bread",
             "Legume-based protein and fibre with satisfying texture — enjoy mindfully and the mood benefit outlasts the meal.")],
        "Drinks":    [
            ("Mango Lassi with Cardamom",
             "Probiotic base, natural mango sugars, and cardamom's GABA effect make this a peak-mood maintenance drink."),
            ("Rose Sherbet with Basil Seeds",
             "Cooling and antioxidant-rich; sabja seeds extend satiety and prevent post-elation crash."),
            ("Filter Coffee with Jaggery",
             "Chlorogenic acids modulate dopamine reuptake; jaggery avoids the white-sugar insulin spike — a science-sound classic.")],
        "default":   [
            ("Sambar Rice with Ghee",
             "Butyrate from ghee nourishes gut lining; lentil protein sustains neurotransmitter supply during elevated mood."),
            ("Sprouts Salad with Lemon and Pomegranate",
             "Polyphenols protect neurons during high-dopamine states; sprouts deliver bioavailable zinc."),
            ("Ragi Mudde with Greens",
             "Calcium and iron in ragi are mood-stabilising minerals; a traditional grounding choice for sustained wellbeing.")],
    },
    "worst": {
        "Sweet":     [
            ("Warm Oatmeal with Banana and Honey",
             "Complex carbs gradually raise tryptophan uptake — the gentlest dietary route out of low mood. Avoid refined sweets when feeling worst."),
            ("Dates and Walnut Energy Ball",
             "Omega-3 in walnut is clinically shown to reduce depressive symptoms within 30 minutes of consumption."),
            ("Warm Turmeric Milk",
             "Curcumin crosses the blood-brain barrier and inhibits inflammatory cytokines that sustain low-mood states. The warmth adds psychological comfort.")],
        "Spicy":     [
            ("Rasam with Pepper and Garlic",
             "Allicin in garlic and piperine in pepper are anti-inflammatory and mildly anxiolytic — a gentle reset without aggravating the gut."),
            ("Ginger and Tulsi Herbal Tea",
             "Adaptogenic tulsi reduces cortisol; ginger settles the stomach often upset during low emotional states."),
            ("Moong Dal Khichdi",
             "Easy to digest; split green gram provides folate — a deficiency strongly linked to depressive states. Comfort without culpability.")],
        "Salty":     [
            ("Warm Vegetable Broth",
             "Probiotics restore gut-brain communication disrupted by stress; warm liquid is sensorially calming for low-mood states."),
            ("Steamed Vegetables with Lemon and Rock Salt",
             "Vitamin C boosts cortisol clearance; the simplicity is intentional — overstimulation worsens low-mood states."),
            ("Lightly Salted Pumpkin Seeds",
             "Tryptophan and zinc combination is among the most evidence-backed dietary interventions for low mood.")],
        "Fast food": [
            ("Homemade Vegetable Soup",
             "Warm, nourishing, and easily digested — the antidote to what fast food does to the inflamed gut during low mood."),
            ("Curd Rice with Pomegranate",
             "Probiotics from curd and polyphenols from pomegranate work synergistically on the gut-brain axis to lift low states."),
            ("Steamed Idli with Tomato Chutney",
             "Fermented, light, and tryptophan-rich. When feeling worst, the gut is often inflamed — idli is among the safest, most soothing options.")],
        "Drinks":    [
            ("Warm Lemon and Honey Water",
             "Vitamin C from lemon clears cortisol; honey raises insulin gently, helping tryptophan cross into the brain."),
            ("Banana and Almond Milk Smoothie",
             "Magnesium from almond milk reduces anxiety; potassium from banana is rapidly depleted during emotional lows."),
            ("Plain Buttermilk with Cumin",
             "Probiotics address gut inflammation that correlates strongly with low-mood states; cumin reduces bloating that accompanies emotional distress.")],
        "default":   [
            ("Brown Rice with Sambar",
             "Serotonin-precursor tryptophan in lentils, combined with carbs to carry it across the blood-brain barrier — a pharmacologically sound meal for worst moods."),
            ("Boiled Egg on Whole-Grain Toast",
             "B12, choline, and complete protein in egg are direct precursors to mood-regulating neurotransmitters depleted when feeling worst."),
            ("Warm Ashwagandha Milk",
             "Adaptogen clinically shown to lower cortisol by up to 28% within 8 weeks — the most targeted nutritional reset for low-mood states.")],
    },
}

def get_suggestions(predicted_mood, craving_type):
    bank      = SUGGESTIONS.get(predicted_mood.strip().lower(), SUGGESTIONS["better"])
    crave_key = craving_type.strip().capitalize() if craving_type else "default"
    options   = bank.get(crave_key, bank.get("default", []))
    if not options:
        for v in bank.values():
            if v:
                options = v; break
    pool = options[:]
    random.shuffle(pool)
    return pool[:3]

# ─────────────────────────────────────────
#  BEHAVIOURAL INSIGHT
# ─────────────────────────────────────────
def generate_insight(name, stressed, not_hungry, craving_time, craving_strength, cravings_yn, predicted_mood):
    parts = []
    if stressed.lower() == "yes":
        parts.append(
            f"{name} shows a clear stress-eating pattern — cortisol spikes directly trigger appetite signals "
            f"regardless of actual caloric need. A structured 3-minute breathing pause before any stress-driven "
            f"meal can reduce intake by up to 30% without any willpower effort."
        )
    elif stressed.lower() == "sometimes":
        parts.append(
            f"{name} occasionally eats more under stress — this is the early stage of an emotionally conditioned "
            f"food response. Identifying the specific stressor now and pairing it with a non-food ritual prevents "
            f"this from hardening into a consistent pattern."
        )
    if not_hungry.lower() == "yes":
        parts.append(
            f"Eating outside genuine hunger signals suggests {name} may be using food as an emotional regulator. "
            f"A simple 'hunger check' — asking 'would I eat a plain apple right now?' — accurately distinguishes "
            f"real hunger from emotional urge in over 80% of cases."
        )
    elif not_hungry.lower() == "sometimes":
        parts.append(
            f"{name} sometimes eats without hunger, pointing to situational or boredom-driven eating. "
            f"Drinking a large glass of water and waiting 10 minutes resolves this trigger in most cases, "
            f"as thirst and mild emotional restlessness produce identical brain signals."
        )
    if craving_strength.lower() in ["strong","very strong"]:
        parts.append(
            f"{name}'s high craving intensity reflects elevated dopamine reward sensitivity. "
            f"The first three bites of any food carry 80% of the reward signal — a mindful first-bite practice "
            f"can significantly reduce the urge to overeat."
        )
    if craving_time.lower() == "night":
        parts.append(
            f"Night cravings are strongly linked to circadian ghrelin surges peaking between 9 PM and midnight. "
            f"A protein-rich dinner (25-30g) suppresses this surge by up to 40% for {name}."
        )
    elif craving_time.lower() == "afternoon":
        parts.append(
            f"Afternoon cravings signal a cortisol dip that naturally occurs between 2-4 PM. "
            f"{name} can pre-empt this with a light mid-morning protein snack, which blunts the dip "
            f"and prevents the impulsive high-GI reach that follows."
        )
    if predicted_mood.lower() == "worst":
        parts.append(
            f"The low post-meal feeling in {name}'s pattern suggests guilt or physical discomfort after eating "
            f"favourite foods. The key is portion mindfulness, not elimination — restricting a loved food entirely "
            f"increases its neurological reward value by up to 3x, making future overconsumption more likely."
        )
    elif predicted_mood.lower() == "much better":
        parts.append(
            f"{name}'s food choices are strongly mood-positive. Keeping a short log of what you ate on "
            f"'much better' days creates a personal food-mood map more accurate than any general guideline."
        )
    if not parts:
        parts.append(
            f"{name}'s eating pattern is relatively balanced and less reactively emotional. "
            f"Maintaining consistent meal timing within a 30-minute window each day and dietary variety "
            f"across macronutrient groups will sustain both metabolic and psychological wellbeing long-term."
        )
    return " ".join(parts[:2])

# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:1.5rem 0 .5rem;'>
        <div style='font-family:"Cormorant Garamond",Georgia,serif;font-size:1.6rem;
                    font-weight:700;color:#c8a96e;letter-spacing:.1em;'>SnackSync</div>
        <div style='font-size:.62rem;letter-spacing:.25em;text-transform:uppercase;
                    color:#6e6b63;margin-top:.3rem;'>Intelligence Dashboard</div>
    </div>
    <div style='height:1px;background:rgba(255,255,255,0.07);margin:1rem 0;'></div>
    """, unsafe_allow_html=True)
    st.markdown(f"""
    <div class='sb-stat'><span class='sb-val'>{accuracy*100:.1f}%</span><span class='sb-lbl'>Model Accuracy</span></div>
    <div class='sb-stat'><span class='sb-val'>{len(df)}</span><span class='sb-lbl'>Records Trained</span></div>
    <div class='sb-stat'><span class='sb-val'>{len(FEATURE_COLS)}</span><span class='sb-lbl'>Feature Signals</span></div>
    <div style='height:1px;background:rgba(255,255,255,0.07);margin:1rem 0;'></div>
    <div style='font-size:.71rem;color:#6e6b63;line-height:1.85;padding:0 .2rem;'>
    SnackSync analyses your eating behaviour using a Decision Tree trained on real survey data to predict
    your post-meal emotional state and surface personalised, evidence-based food suggestions.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
#  HERO
# ─────────────────────────────────────────
st.markdown("""
<div class='snack-hero'>
    <div class='snack-title'>SnackSync</div>
    <div class='snack-subtitle'>Understand your cravings. Improve your choices.</div>
</div>
""", unsafe_allow_html=True)

# helper
def pick(label, col):
    return st.selectbox(label, EXACT_OPTIONS[col], key=col)

# ─────────────────────────────────────────
#  SECTION 1 — PERSONAL INFO
# ─────────────────────────────────────────
st.markdown("<div class='sec-label'>01 — Personal Info</div>", unsafe_allow_html=True)
c1,c2,c3,c4 = st.columns([1.3,1,1,1])
with c1: user_name = st.text_input("Your Name", placeholder="Enter your name")
with c2: age_group = pick("Age Group","Age Group")
with c3: gender    = pick("Gender","Gender")
with c4: meals     = pick("How many meals do you eat per day?","How many meals do you eat per day?")

st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,rgba(255,255,255,0.07),transparent);margin:1.5rem 0;'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  SECTION 2 — EATING HABITS
# ─────────────────────────────────────────
st.markdown("<div class='sec-label'>02 — Eating Habits by Mood</div>", unsafe_allow_html=True)
c5,c6,c7 = st.columns(3)
with c5: happy_food = pick("What do you usually eat when you feel HAPPY?","What do you usually eat when you feel HAPPY?")
with c6: sad_food   = pick("What do you usually eat when you feel SAD?","What do you usually eat when you feel SAD?")
with c7: bored_food = pick("What do you usually eat when you feel BORED?","What do you usually eat when you feel BORED?")
c8,c9 = st.columns(2)
with c8: stressed_eat = pick("Do you eat more when stressed?","Do you eat more when stressed?")
with c9: not_hungry   = pick("Do you eat even when you are not hungry?","Do you eat even when you are not hungry?")

st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,rgba(255,255,255,0.07),transparent);margin:1.5rem 0;'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  SECTION 3 — CRAVING BEHAVIOUR
# ─────────────────────────────────────────
st.markdown("<div class='sec-label'>03 — Craving Behaviour</div>", unsafe_allow_html=True)
c10,c11,c12,c13 = st.columns(4)
with c10: cravings_yn  = pick("Do you get food cravings based on your mood?","Do you get food cravings based on your mood?")
with c11: craving_type = pick("What type of food do you crave the most?","What type of food do you crave the most?")
with c12: craving_time = pick("When do you get cravings the most?","When do you get cravings the most?")
with c13: craving_str  = pick("How strong are your cravings?","How strong are your cravings?")

# ─────────────────────────────────────────
#  BUTTON
# ─────────────────────────────────────────
st.markdown("<div style='height:.6rem;'></div>", unsafe_allow_html=True)
_,btn_col,_ = st.columns([1.5,2,1.5])
with btn_col: analyze = st.button("Analyze My Habit")

# ─────────────────────────────────────────
#  PREDICTION + OUTPUT
# ─────────────────────────────────────────
if analyze:
    display_name = user_name.strip() if user_name.strip() else "You"

    with st.spinner("Mapping your behavioural signature..."):
        time.sleep(0.7)
        raw = {
            "Age Group": age_group, "Gender": gender,
            "How many meals do you eat per day?": meals,
            "What do you usually eat when you feel HAPPY?": happy_food,
            "What do you usually eat when you feel SAD?":   sad_food,
            "What do you usually eat when you feel BORED?": bored_food,
            "Do you get food cravings based on your mood?": cravings_yn,
            "What type of food do you crave the most?":     craving_type,
            "When do you get cravings the most?":           craving_time,
            "How strong are your cravings?":                craving_str,
            "Do you eat more when stressed?":               stressed_eat,
            "Do you eat even when you are not hungry?":     not_hungry,
        }
        user_df = pd.DataFrame([raw]).reindex(columns=FEATURE_COLS, fill_value="Unknown")
        for col in user_df.columns:
            le  = encoders.get(col)
            val = str(user_df[col].iloc[0])
            if le is None:
                user_df[col] = 0
            elif val in le.classes_:
                user_df[col] = le.transform([val])
            else:
                user_df[col] = le.transform([le.classes_[0]])

        pred_enc       = model.predict(user_df)[0]
        predicted_mood = encoders[TARGET_COL].inverse_transform([pred_enc])[0]
        suggestions    = get_suggestions(predicted_mood, craving_type)
        insight        = generate_insight(display_name, stressed_eat, not_hungry,
                                          craving_time, craving_str, cravings_yn, predicted_mood)

    # display mapping
    mood_map = {
        "better":      ("Better",      "Your food choices provide a positive emotional lift.",       "#c8a96e"),
        "much better": ("Much Better", "Your food-mood alignment is working strongly in your favour.","#6ab090"),
        "worst":       ("Worse",       "Your current food pattern may be working against your mood.","#c07070"),
    }
    mood_title, mood_subtitle, mood_color = mood_map.get(
        predicted_mood.lower(),
        (predicted_mood.capitalize(), "Based on your behavioural profile.", "#c8a96e")
    )

    # build cards — pure inline styles, no CSS classes
    cards_html = ""
    for food_name, reason in suggestions:
        cards_html += (
            f"<div style='flex:1;min-width:200px;max-width:340px;"
            f"background:rgba(255,255,255,0.04);"
            f"border:1px solid rgba(255,255,255,0.09);"
            f"border-radius:14px;padding:1.4rem 1.2rem;'>"
            f"<div style='font-family:\"Cormorant Garamond\",Georgia,serif;"
            f"font-size:1.18rem;font-weight:600;color:#e8e4dc;"
            f"margin-bottom:.5rem;letter-spacing:.02em;'>{food_name}</div>"
            f"<div style='font-size:.78rem;color:#6e6b63;line-height:1.65;'>{reason}</div>"
            f"</div>"
        )

    # ONE atomic st.markdown call — zero CSS classes in the dynamic block
    st.markdown(
        f"<div style='height:1px;background:linear-gradient(90deg,transparent,"
        f"rgba(255,255,255,0.07),transparent);margin:2rem 0;'></div>"
        f"<div style='background:linear-gradient(135deg,rgba(200,169,110,0.07) 0%,"
        f"rgba(123,108,173,0.05) 100%);border:1px solid rgba(200,169,110,0.2);"
        f"border-radius:20px;padding:2.6rem 2.4rem;"
        f"box-shadow:0 8px 60px rgba(0,0,0,0.38);position:relative;'>"
        f"<div style='position:absolute;top:0;left:10%;right:10%;height:1px;"
        f"background:linear-gradient(90deg,transparent,{mood_color},transparent);'></div>"
        f"<div style='font-size:.66rem;letter-spacing:.3em;text-transform:uppercase;"
        f"color:#6e6b63;margin-bottom:.55rem;'>"
        f"Post-meal emotional state — {display_name}</div>"
        f"<div style='font-family:\"Cormorant Garamond\",Georgia,serif;"
        f"font-size:clamp(2.2rem,5vw,3.6rem);font-weight:700;"
        f"letter-spacing:.05em;color:{mood_color};line-height:1;margin-bottom:.4rem;'>"
        f"{mood_title}</div>"
        f"<div style='font-size:.8rem;color:#6e6b63;margin-bottom:2rem;'>{mood_subtitle}</div>"
        f"<div style='font-size:.66rem;letter-spacing:.3em;text-transform:uppercase;"
        f"color:{mood_color};margin-bottom:1rem;padding-bottom:.5rem;"
        f"border-bottom:1px solid rgba(255,255,255,0.06);'>Tailored Food Recommendations</div>"
        f"<div style='display:flex;gap:1rem;flex-wrap:wrap;margin-bottom:2rem;'>{cards_html}</div>"
        f"<div style='background:rgba(123,108,173,0.08);border:1px solid rgba(123,108,173,0.18);"
        f"border-radius:12px;padding:1.4rem 1.6rem;'>"
        f"<div style='font-size:.63rem;letter-spacing:.28em;text-transform:uppercase;"
        f"color:#7b6cad;margin-bottom:.6rem;font-weight:500;'>Behavioural Insight</div>"
        f"<div style='font-size:.86rem;color:#e8e4dc;line-height:1.8;'>{insight}</div>"
        f"</div></div>"
        f"<div style='text-align:center;margin-top:1.2rem;'>"
        f"<span style='display:inline-block;background:rgba(106,176,144,0.09);"
        f"border:1px solid rgba(106,176,144,0.25);border-radius:100px;"
        f"padding:.38rem 1.4rem;font-size:.72rem;letter-spacing:.1em;"
        f"color:#6ab090;font-weight:500;'>"
        f"Model Accuracy: {accuracy*100:.1f}%&nbsp;&nbsp;|&nbsp;&nbsp;"
        f"Decision Tree Classifier&nbsp;&nbsp;|&nbsp;&nbsp;{len(df)} responses"
        f"</span></div>",
        unsafe_allow_html=True
    )
