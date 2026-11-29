"""
Capital Structure · Dr. Shalini Velappan, IIM Tiruchirappalli
Find the debt ratio that minimises WACC.

WACC = (E/V) × Ke + (D/V) × Kd × (1 − t)
     = Ku − t × Ku × (D/V) + (1 − t) × (D/V) × spread
Optimum: t × Ku = (1 − t) × [spread + (D/V) × change in spread]
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import brentq

NAVY, ORG, GRN, RED, GREY = "#213F9A", "#B05C1A", "#1E7A45", "#B23A48", "#5B6075"

st.set_page_config(page_title="Capital Structure", page_icon="⚖️", layout="wide")
st.markdown(f"""
<style>
h1, h2, h3 {{ color: {NAVY}; }}
div[data-testid="stMetricValue"] {{ color: {NAVY}; }}
.big-note {{ background:#FCEBDD; border-left:6px solid #E8893A; padding:12px 16px; border-radius:6px; font-size:1.05rem; }}
.ok-note {{ background:#E6F4EC; border-left:6px solid {GRN}; padding:12px 16px; border-radius:6px; font-size:1.05rem; }}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ model
DEFAULT_LADDER = pd.DataFrame({
    "Debt ratio up to (%)": [10, 20, 30, 40, 50, 60, 70, 80],
    "Rating": ["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "CC"],
    "Spread over Rf (%)": [0.8, 1.2, 1.8, 2.8, 4.5, 7.0, 10.0, 14.0],
})


def ladder_spread(w, ladder):
    """Step-function spread: the rating band that w falls into."""
    ladder = ladder.sort_values("Debt ratio up to (%)")
    caps = ladder["Debt ratio up to (%)"].to_numpy() / 100
    spr = ladder["Spread over Rf (%)"].to_numpy()
    idx = np.searchsorted(caps, np.asarray(w) - 1e-12, side="left")
    idx = np.clip(idx, 0, len(spr) - 1)
    return spr[idx]


def ladder_rating(w, ladder):
    ladder = ladder.sort_values("Debt ratio up to (%)")
    caps = ladder["Debt ratio up to (%)"].to_numpy() / 100
    i = int(np.clip(np.searchsorted(caps, w - 1e-12, side="left"), 0, len(caps) - 1))
    return ladder["Rating"].iloc[i]


def build(p):
    """Return functions s(w) and s'(w) for the chosen spread model."""
    if p["model"] == "Smooth curve":
        a, b, n = p["a"], p["b"], p["n"]
        s = lambda w: a + b * np.power(w, n)
        ds = lambda w: b * n * np.power(w, n - 1) if n != 0 else 0 * w
    else:
        s = lambda w: ladder_spread(w, p["ladder"])
        ds = None
    if p["fixed_spread"]:  # Midland's spreadsheet: spread never moves
        s0 = float(s(np.array([0.0]))[0])
        s = lambda w: np.full_like(np.asarray(w, dtype=float), s0)
        ds = lambda w: 0 * np.asarray(w, dtype=float)
    return s, ds


def frame(p, w):
    s, _ = build(p)
    Ku = p["rf"] + p["ba"] * p["mrp"]
    w = np.asarray(w, dtype=float)
    de = w / (1 - w)
    be = p["ba"] * (1 + (1 - p["t"]) * de)
    ke = p["rf"] + be * p["mrp"]
    spread = s(w)
    kd = p["rf"] + spread
    kd_at = kd * (1 - p["t"])
    wacc = (1 - w) * ke + w * kd_at
    return pd.DataFrame({"w": w, "D/E": de, "Equity beta": be, "Ke": ke, "Spread": spread, "Kd": kd,
                         "Kd after tax": kd_at, "WACC": wacc,
                         "Tax benefit": p["t"] * Ku * w, "Credit cost": (1 - p["t"]) * w * spread}), Ku


def optimise(p, wmax):
    """Exact optimum for the smooth curve (first-order condition), grid search otherwise."""
    grid = np.linspace(0, wmax, 4001)
    df, Ku = frame(p, grid)
    i = int(df["WACC"].idxmin())
    w_star, method = float(grid[i]), "grid search"
    s, ds = build(p)
    if ds is not None and not p["fixed_spread"]:
        foc = lambda w: p["t"] * Ku - (1 - p["t"]) * (s(w) + w * ds(w))
        try:
            if foc(1e-9) > 0 > foc(wmax):
                w_star, method = brentq(foc, 1e-9, wmax), "first-order condition"
        except Exception:
            pass
    row, _ = frame(p, [w_star])
    return w_star, row.iloc[0], Ku, method


# ------------------------------------------------------------------ learning content
def _box(text, kind="info"):
    css = {"info": ("#EEF2FA", NAVY), "analogy": ("#FCEBDD", "#E8893A"), "trap": ("#FBECEE", RED),
           "india": ("#E6F4EC", GRN)}[kind]
    st.markdown(f"<div style='background:{css[0]};border-left:6px solid {css[1]};padding:10px 14px;"
                f"border-radius:6px;margin:6px 0 10px 0'>{text}</div>", unsafe_allow_html=True)


CONCEPTS = [
    dict(t="1 · What is capital structure?",
         plain="Every rupee in a company comes from **owners** (equity) or **lenders** (debt). Owners are paid last and keep whatever "
               "is left, so they want a higher return. Lenders are paid first, a fixed amount, so they accept less. "
               "**Capital structure is the mix**, usually measured as D/V (debt ÷ total value) or D/E (debt ÷ equity).",
         latex=[r"\text{D/V} = \frac{\text{D}}{\text{D} + \text{E}} \qquad \text{D/E} = \frac{\text{D/V}}{\text{E/V}} \qquad \text{E/V} = 1 - \text{D/V}"],
         analogy="**Same house, two ways to buy it:** all cash, or 70% home loan. The house is the same house. "
                 "The loan changes how much of the risk sits on your own money.",
         india="TCS has almost no debt. Power utilities and road developers typically borrow heavily.",
         trap="D/E and D/V are not the same. D/E = 1 means D/V = 50%; D/E = 0.5 means D/V = 33%."),
    dict(t="2 · Modigliani–Miller I: the pizza (no taxes)",
         plain="In a perfect world (no taxes, no bankruptcy costs, everyone borrows on the same terms), **a company's value comes "
               "from its business cash flows, not from how they are sliced** between owners and lenders.",
         latex=[r"\text{V(levered)} = \text{V(unlevered)}"],
         analogy="**Pizza:** 'Cut my pizza into four slices, please. I'm not hungry enough for eight.' Slicing changes the pieces, "
                 "not the pizza. **🪙 Coin game, Round 1:** both shops end with 12 coins.",
         india="Nobody thinks the world is perfect. MM is the benchmark: relax one assumption at a time and see exactly what debt does.",
         trap="MM doesn't say capital structure never matters. It says it matters only because of taxes, distress costs, "
              "information and incentives."),
    dict(t="3 · Modigliani–Miller II: cheap debt makes equity dearer",
         plain="First, meet **Ku**: the return investors would want from the business **if it had no debt at all** "
               "(the unlevered cost of capital, Ku = Rf + βA × MRP). In the coin game it's Shanti's 20%. "
               "As debt rises, owners carry more risk, so **their required return Ke rises in a straight line above Ku**. That exactly cancels "
               "the cheaper debt, so **WACC stays at Ku** (without taxes).",
         latex=[r"\text{Ke} = \text{Ku} + (\text{Ku} - \text{Kd}) \times \text{D/E}",
                r"\text{WACC} = (\text{E/V}) \times \text{Ke} + (\text{D/V}) \times \text{Kd} = \text{Ku} \quad (\text{no tax})"],
         analogy="**See-saw:** debt pushes Ke up on one side; the pivot (WACC) stays put. **🪙 Coin game:** Lata earns 30% = 20% + "
                 "(20% − 10%) × 1, and WACC = ½ × 30% + ½ × 10% = 20%.",
         india="'Debt is cheaper, so it lowers our cost of capital' is the most common boardroom claim. Without taxes, it's wrong.",
         trap="Forgetting that Ke rises. Swapping 10% debt for 20% equity looks like a saving only if you hold Ke fixed (the Net Income approach)."),
    dict(t="4 · Debt concentrates risk: levered and unlevered beta",
         plain="Lenders take a fixed amount, so **all the ups and downs of the business land on the owners**. The business is no "
               "riskier; the owners' share is. Asset (unlevered) beta measures business risk; equity (levered) beta adds financial risk.",
         latex=[r"\beta\text{E} = \beta\text{A} \times [1 + (1 - t) \times \text{D/E}] \qquad \beta\text{A} = \beta\text{E} \div [1 + (1 - t) \times \text{D/E}]"],
         analogy="**Dal and tadka:** the plain dal is the business (asset beta). Debt is the tadka: the owner's bowl gets spicier "
                 "(equity beta). **🪙 Coin game:** Lata's pile swings 4 coins, Shanti's 2.",
         india="To value a division or an unlisted firm: take a listed competitor's beta, **unlever** it at the competitor's D/E, "
               "then **relever** at your own target D/E.",
         trap="Using a competitor's equity beta directly. Its debt is baked in; strip it out first."),
    dict(t="5 · Taxes: the interest tax shield",
         plain="Interest is paid **before** tax, so a company with debt pays less tax. That saving stays with investors instead of "
               "going to the government. **With taxes, debt adds value and WACC falls as debt rises.**",
         latex=[r"\text{Tax saved (tax shield)} = \text{Interest} \times t \qquad \text{Real cost of interest} = \text{Interest} \times (1 - t)",
                r"\text{PV of tax shield} = t \times \text{D} \;\; (\text{permanent debt})",
                r"\text{V(levered)} = \text{V(unlevered)} + t \times \text{D} \qquad \text{Ke} = \text{Ku} + (\text{Ku} - \text{Kd})(1 - t) \times \text{D/E}",
                r"\text{WACC} = (\text{E/V}) \times \text{Ke} + (\text{D/V}) \times \text{Kd} \times (1 - t)"],
         analogy="**The government as a silent partner:** every rupee of interest comes with a tax discount. "
                 "**🪙 Coin game, Round 2:** the shop with a loan gives investors 5 coins instead of 4.",
         india="At India's ~25% corporate rate, ₹100 crore of interest saves ₹25 crore of tax (interest × t), so it really costs the company ₹75 crore (interest × (1 − t)).",
         trap="Mixing up the two numbers. Interest × t is the tax <b>saved</b> (it adds value: t × D). Interest × (1 − t) is what the interest <b>really costs</b> (that's why WACC uses Kd × (1 − t)). Same interest, two sides."),
    dict(t="6 · Financial distress and the trade-off theory",
         plain="Too much debt brings **distress costs**: direct (lawyers, courts) and indirect, often bigger (customers leave, "
               "suppliers want cash upfront, staff quit, good projects are skipped). Lenders also charge more. "
               "**Borrow until the tax saving from one more rupee of debt equals the extra distress cost.**",
         latex=[r"\text{V} = \text{V(unlevered)} + \text{PV(tax shield)} - \text{PV(distress costs)}"],
         analogy="**Chilli in the curry:** a little improves it, too much ruins it. **🪙 Coin game, Round 3:** Vakil Uncle takes the first coin.",
         india="Jet Airways (2019): passengers stopped booking long before the planes stopped flying.",
         trap="Thinking the optimum is a precise point. The WACC curve is flat near the bottom: set a target range."),
    dict(t="7 · The early approaches: NI, NOI, Traditional",
         plain="**Net Income:** Ke and Kd fixed, so more debt keeps lowering WACC (borrow the maximum). **Net Operating Income:** Ke "
               "rises just enough to cancel cheap debt, so WACC is flat (MM later proved this). **Traditional:** a moderate amount of "
               "debt lowers WACC, too much raises it (U-shaped; close to the trade-off theory).",
         latex=[], analogy="NI is the optimist, NOI the purist, Traditional the practical manager.",
         india="All three are standard in Indian textbooks and exams.",
         trap="NI's weak link: it assumes owners don't ask for more as debt rises. They do."),
    dict(t="8 · Pecking order, agency, signalling, market timing",
         plain="**Pecking order:** internal funds first, then debt, new shares last, because managers know more than investors "
               "(explains why very profitable firms often have low debt). **Agency:** debt disciplines managers (less spare cash to "
               "waste) but tempts owners with little at stake to gamble with lenders' money. **Signalling:** taking on fixed interest "
               "says 'we're confident'. **Market timing:** issue shares when they're expensive.",
         latex=[], analogy="**Pecking order:** if the owner is suddenly keen to sell you the house, ask why. "
                           "**Agency:** poker with a friend's money: heads I win, tails he loses.",
         india="Share prices tend to fall when companies announce new equity issues.",
         trap="Treating these as rivals to the trade-off theory. Each explains a different part of real behaviour."),
    dict(t="9 · Finding the optimal capital structure",
         plain="Raise debt step by step. At each level, **relever the beta for Ke** and **use the expected rating for Kd**. "
               "WACC first falls (the tax shield wins), then rises (credit costs win). The lowest WACC is the highest value. "
               "This app does exactly that: see the other tabs.",
         latex=[r"\text{WACC} = (\text{E/V}) \times \text{Ke} + (\text{D/V}) \times \text{Kd} \times (1 - t)",
                r"\text{Ke} = \text{Rf} + \beta\text{E} \times \text{MRP} \qquad \text{Kd} = \text{Rf} + \text{spread (from the rating)}"],
         analogy="**The thermostat:** turn it up and the room gets warmer, until the AC trips. Find the setting just before it trips.",
         india="CFOs cross-check with a target rating (A or better), interest cover above 3–4× and net debt/EBITDA under 2.5–3×.",
         trap="Holding Kd fixed as debt rises: WACC then falls forever ('borrow 100%'). Try the 'Hold the spread fixed' toggle."),
]


# ------------------------------------------------------------------ visuals for the concepts tab
import math as _m
import re as _re

STICKY_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Patrick+Hand&display=swap');
.sticky {font-family:'Patrick Hand','Comic Sans MS','Segoe Print',cursive; font-size:1.22rem; line-height:1.35;
  color:#2b2b2b; padding:14px 18px 16px 18px; margin:10px 6px 16px 6px; border-radius:3px;
  box-shadow:3px 5px 10px rgba(0,0,0,0.18); position:relative;}
.sticky:before {content:''; position:absolute; top:-9px; left:50%; width:70px; height:18px; margin-left:-35px;
  background:rgba(255,255,255,0.55); box-shadow:0 1px 2px rgba(0,0,0,0.12); transform:rotate(-2deg);}
.s-yel {background:#FFF59D; transform:rotate(-1deg);}
.s-pink {background:#F8BBD0; transform:rotate(1.2deg);}
.s-blue {background:#BBDEFB; transform:rotate(-0.8deg);}
.s-grn {background:#C8E6C9; transform:rotate(0.9deg);}
.s-org {background:#FFE0B2; transform:rotate(-1.3deg);}
.s-big {font-size:1.35rem;}
.pin-title {font-family:'Patrick Hand',cursive; font-size:1.5rem; color:#213F9A; margin:4px 0 0 4px;}
.vis {text-align:center; margin:6px 0 4px 0;}
.vis svg {max-width:100%; height:auto;}
</style>"""


def sticky(text, color="yel", big=False):
    text = _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    st.markdown(f"<div class='sticky s-{color}{' s-big' if big else ''}'>{text}</div>", unsafe_allow_html=True)


def svg(s):
    st.markdown(f"<div class='vis'>{s}</div>", unsafe_allow_html=True)


def _sector(cx, cy, r, a0, a1, fill):
    x0, y0 = cx + r * _m.cos(_m.radians(a0)), cy + r * _m.sin(_m.radians(a0))
    x1, y1 = cx + r * _m.cos(_m.radians(a1)), cy + r * _m.sin(_m.radians(a1))
    large = 1 if (a1 - a0) > 180 else 0
    return (f"<path d='M{cx},{cy} L{x0:.1f},{y0:.1f} A{r},{r} 0 {large} 1 {x1:.1f},{y1:.1f} Z' fill='{fill}' "
            f"stroke='#8D5524' stroke-width='3'/>")


def _pizza(cx, cy, r, slices):
    """slices: list of (degrees, fill)."""
    out = [f"<circle cx='{cx}' cy='{cy}' r='{r + 10}' fill='#D9A05B' stroke='#8D5524' stroke-width='3'/>"]
    a = -90
    for deg, fill in slices:
        out.append(_sector(cx, cy, r, a, a + deg, fill)); a += deg
    for dx, dy in [(-40, -50), (35, -45), (-55, 15), (10, 5), (50, 35), (-15, 55), (-5, -85), (70, -10)]:
        out.append(f"<circle cx='{cx + dx}' cy='{cy + dy}' r='9' fill='#C62828' opacity='0.85'/>")
    return "".join(out)


def vis_capital_structure():
    def bar(x, label, d, sub):
        h = 200; dh = h * d
        return (f"<rect x='{x}' y='{60}' width='120' height='{h - dh}' rx='8' fill='#F4A259'/>"
                f"<rect x='{x}' y='{60 + h - dh}' width='120' height='{dh}' rx='8' fill='#213F9A'/>"
                f"<text x='{x + 60}' y='{60 + (h - dh) / 2 + 6}' text-anchor='middle' font-size='17' fill='#3a2a00' font-weight='bold'>Equity {1 - d:.0%}</text>"
                + (f"<text x='{x + 60}' y='{60 + h - dh / 2 + 6}' text-anchor='middle' font-size='17' fill='white' font-weight='bold'>Debt {d:.0%}</text>" if d > 0.05 else "")
                + f"<text x='{x + 60}' y='290' text-anchor='middle' font-size='18' font-weight='bold' fill='#213F9A'>{label}</text>"
                f"<text x='{x + 60}' y='312' text-anchor='middle' font-size='14' fill='#5B6075'>{sub}</text>")
    return (f"<svg viewBox='0 0 600 330' xmlns='http://www.w3.org/2000/svg' font-family='Arial'>"
            f"<text x='300' y='32' text-anchor='middle' font-size='20' font-weight='bold' fill='#33384D'>Where each ₹100 came from</text>"
            + bar(60, "IT services", 0.02, "almost no debt") + bar(240, "FMCG", 0.15, "a little debt") + bar(420, "Power utility", 0.55, "lots of debt")
            + "</svg>")


def vis_pizza():
    EQ, DB = "#F9C74F", "#5DADE2"
    left = _pizza(150, 165, 110, [(90, EQ)] * 4)
    right = _pizza(450, 165, 110, [(90, EQ), (90, EQ), (36, EQ), (144, DB)])
    return (f"<svg viewBox='0 0 600 360' xmlns='http://www.w3.org/2000/svg' font-family='Arial'>{left}{right}"
            f"<text x='300' y='180' text-anchor='middle' font-size='54' font-weight='bold' fill='#1E7A45'>=</text>"
            f"<text x='150' y='318' text-anchor='middle' font-size='18' font-weight='bold' fill='#33384D'>All owners</text>"
            f"<text x='150' y='342' text-anchor='middle' font-size='16' fill='#5B6075'>₹1,000 cr</text>"
            f"<text x='450' y='318' text-anchor='middle' font-size='18' font-weight='bold' fill='#33384D'>60% owners + 40% lenders</text>"
            f"<text x='450' y='342' text-anchor='middle' font-size='16' fill='#5B6075'>still ₹1,000 cr</text>"
            f"<rect x='395' y='8' width='16' height='16' fill='{EQ}' stroke='#8D5524'/><text x='416' y='22' font-size='14'>owners</text>"
            f"<rect x='480' y='8' width='16' height='16' fill='{DB}' stroke='#8D5524'/><text x='501' y='22' font-size='14'>lenders</text>"
            f"</svg>")


def vis_seesaw(de):
    ku, kd = 20, 10
    ke = ku + (ku - kd) * de
    tilt = min(18, 6 + de * 8)
    return (f"<svg viewBox='0 0 600 300' xmlns='http://www.w3.org/2000/svg' font-family='Arial'>"
            f"<polygon points='300,200 260,270 340,270' fill='#213F9A'/>"
            f"<text x='300' y='292' text-anchor='middle' font-size='16' font-weight='bold' fill='#213F9A'>WACC stays {ku}%</text>"
            f"<g transform='rotate({-tilt} 300 200)'>"
            f"<rect x='70' y='190' width='460' height='16' rx='6' fill='#8D5524'/>"
            f"<rect x='80' y='120' width='120' height='70' rx='10' fill='#5DADE2'/>"
            f"<text x='140' y='150' text-anchor='middle' font-size='17' fill='white' font-weight='bold'>Debt</text>"
            f"<text x='140' y='174' text-anchor='middle' font-size='17' fill='white'>Kd {kd}%</text>"
            f"<rect x='400' y='120' width='120' height='70' rx='10' fill='#F4A259'/>"
            f"<text x='460' y='150' text-anchor='middle' font-size='17' fill='#3a2a00' font-weight='bold'>Equity</text>"
            f"<text x='460' y='174' text-anchor='middle' font-size='17' fill='#3a2a00'>Ke {ke:.0f}%</text></g>"
            f"<text x='300' y='34' text-anchor='middle' font-size='18' font-weight='bold' fill='#33384D'>More cheap debt pushes Ke up; the pivot doesn't move</text>"
            f"<text x='300' y='60' text-anchor='middle' font-size='16' fill='#5B6075'>Ku 20%, Kd 10%, D/E = {de:.2f}: Ke = 20% + 10% × {de:.2f} = {ke:.1f}%</text>"
            f"</svg>")


def vis_bowls(de, t=0.0):
    ba = 1.0; be = ba * (1 + (1 - t) * de)
    n_chilli = int(round(de * 8))
    rng = np.random.default_rng(7)
    dots = "".join(f"<circle cx='{430 + rng.uniform(-70, 70):.0f}' cy='{150 + rng.uniform(-14, 14):.0f}' r='6' fill='#C62828'/>"
                   for _ in range(n_chilli))
    dots += "".join(f"<circle cx='{430 + rng.uniform(-70, 70):.0f}' cy='{150 + rng.uniform(-14, 14):.0f}' r='3.5' fill='#3E2723'/>"
                    for _ in range(n_chilli))

    def bowl(cx, inner):
        return (f"<ellipse cx='{cx}' cy='150' rx='100' ry='28' fill='{inner}' stroke='#8D5524' stroke-width='3'/>"
                f"<path d='M{cx - 100},150 Q{cx - 95},245 {cx},245 Q{cx + 95},245 {cx + 100},150' fill='#E0E0E0' stroke='#8D5524' stroke-width='3'/>"
                f"<ellipse cx='{cx}' cy='150' rx='100' ry='28' fill='{inner}' stroke='#8D5524' stroke-width='3'/>")
    steam = "".join(f"<path d='M{x},110 q10,-15 0,-30 q-10,-15 0,-30' stroke='#B0BEC5' stroke-width='3' fill='none'/>" for x in (150, 175, 405, 430, 455))
    return (f"<svg viewBox='0 0 600 310' xmlns='http://www.w3.org/2000/svg' font-family='Arial'>{steam}"
            f"{bowl(170, '#F2C14E')}{bowl(430, '#E9A23B')}{dots}"
            f"<text x='170' y='275' text-anchor='middle' font-size='18' font-weight='bold' fill='#33384D'>Plain dal = the business</text>"
            f"<text x='170' y='298' text-anchor='middle' font-size='17' fill='#213F9A'>βA = {ba:.2f}</text>"
            f"<text x='430' y='275' text-anchor='middle' font-size='18' font-weight='bold' fill='#33384D'>Dal + tadka = the owners' bowl</text>"
            f"<text x='430' y='298' text-anchor='middle' font-size='17' fill='#C62828'>βE = {ba:.2f} × [1 + {1 - t:.2f} × {de:.2f}] = {be:.2f}</text>"
            f"</svg>")


def vis_tax_coins():
    def coins(x0, y, items):
        out, x = [], x0
        for n, col, lab in items:
            for i in range(n):
                out.append(f"<circle cx='{x + i * 34}' cy='{y}' r='15' fill='{col}' stroke='#7a5c00' stroke-width='2'/>"
                           f"<text x='{x + i * 34}' y='{y + 5}' text-anchor='middle' font-size='12' font-weight='bold' fill='#3a2a00'>₹1</text>")
            out.append(f"<text x='{x + (n - 1) * 17}' y='{y + 38}' text-anchor='middle' font-size='14' fill='#33384D'>{lab}</text>")
            x += n * 34 + 26
        return "".join(out)
    GOLD, GREY, BLUE = "#F9C74F", "#BDBDBD", "#90CAF9"
    return (f"<svg viewBox='0 0 640 300' xmlns='http://www.w3.org/2000/svg' font-family='Arial'>"
            f"<text x='20' y='34' font-size='18' font-weight='bold' fill='#213F9A'>Profit 8 coins · tax 50% (coin game, Round 2)</text>"
            f"<text x='20' y='88' font-size='17' font-weight='bold' fill='#33384D'>No loan</text>"
            + coins(150, 82, [(4, GREY, "taxman 4"), (4, GOLD, "owners 4")]) +
            f"<text x='20' y='190' font-size='17' font-weight='bold' fill='#33384D'>With loan</text>"
            + coins(150, 184, [(2, BLUE, "lender 2"), (3, GREY, "taxman 3"), (3, GOLD, "owner 3")]) +
            f"<rect x='150' y='250' width='470' height='38' rx='8' fill='#E6F4EC' stroke='#1E7A45'/>"
            f"<text x='385' y='275' text-anchor='middle' font-size='17' font-weight='bold' fill='#1E7A45'>Investors get 4 vs 5: the extra coin is the tax shield</text>"
            f"</svg>")


def vis_ladder():
    steps = [("1", "Own profits", "cheapest, no questions", "#1E7A45"), ("2", "Borrow", "fixed cost, some signal", "#213F9A"),
             ("3", "New shares", "last resort: 'why now?'", "#B23A48")]
    out = []
    for i, (n, t, s, c) in enumerate(steps):
        x, y = 40 + i * 185, 220 - i * 70
        out.append(f"<rect x='{x}' y='{y}' width='175' height='{60 + i * 70}' rx='10' fill='{c}' opacity='0.92'/>"
                   f"<text x='{x + 87}' y='{y + 30}' text-anchor='middle' font-size='20' font-weight='bold' fill='white'>{n} · {t}</text>"
                   f"<text x='{x + 87}' y='{y + 52}' text-anchor='middle' font-size='14' fill='white'>{s}</text>")
    return (f"<svg viewBox='0 0 600 300' xmlns='http://www.w3.org/2000/svg' font-family='Arial'>"
            f"<text x='300' y='40' text-anchor='middle' font-size='19' font-weight='bold' fill='#33384D'>The pecking order: climb only when you must</text>"
            + "".join(out) + "</svg>")


def fig_mm2():
    de = np.linspace(0, 2, 41); ku, kd = 20, 10
    f = go.Figure()
    f.add_trace(go.Scatter(x=de, y=ku + (ku - kd) * de, name="Ke", line=dict(color=ORG, width=4)))
    f.add_trace(go.Scatter(x=de, y=np.full_like(de, kd), name="Kd", line=dict(color="#5DADE2", width=4)))
    f.add_trace(go.Scatter(x=de, y=np.full_like(de, ku), name="WACC", line=dict(color=NAVY, width=5)))
    f.update_layout(height=300, template="simple_white", xaxis_title="D/E", yaxis_title="%", font=dict(size=14),
                    legend=dict(orientation="h", y=1.15), margin=dict(t=30, b=40))
    return f


def fig_tradeoff():
    # same numbers as the deck's trade-off slide: VU ₹100 cr, tax 25%, distress 0.5 / 2 / 6 / 14
    d = np.array([0, 20, 40, 60, 80]); ts = 0.25 * d; dc = np.array([0, 0.5, 2, 6, 14]); v = 100 + ts - dc
    f = go.Figure()
    f.add_trace(go.Scatter(x=d, y=100 + ts, name="With tax shield only", mode="lines+markers", line=dict(color=GRN, width=3, dash="dash")))
    f.add_trace(go.Scatter(x=d, y=v, name="Tax shield − distress", mode="lines+markers", line=dict(color=NAVY, width=5), marker=dict(size=9)))
    f.add_trace(go.Scatter(x=d, y=np.full_like(d, 100.0), name="No debt (₹100 cr)", mode="lines", line=dict(color=GREY, width=2, dash="dot")))
    i = int(np.argmax(v))
    f.add_trace(go.Scatter(x=[d[i]], y=[v[i]], mode="markers+text", marker=dict(size=18, color=RED, symbol="star"),
                           text=[f"best ≈ ₹{d[i]:.0f} cr debt → ₹{v[i]:.0f} cr"], textposition="top center", showlegend=False))
    f.update_layout(height=320, template="simple_white", xaxis_title="Debt (₹ crore)", yaxis_title="Firm value (₹ crore)",
                    font=dict(size=14), legend=dict(orientation="h", y=1.18), margin=dict(t=40, b=40), yaxis_range=[97, 122])
    return f


def fig_ni_noi():
    w = np.linspace(0, 0.8, 81); ku, kd = 20, 10
    ni = (1 - w) * ku + w * kd
    trad = ku - 12 * w + 22 * w ** 2
    f = go.Figure()
    f.add_trace(go.Scatter(x=w * 100, y=ni, name="NI: keeps falling", line=dict(color=RED, width=4)))
    f.add_trace(go.Scatter(x=w * 100, y=np.full_like(w, ku), name="NOI / MM: flat", line=dict(color=NAVY, width=4)))
    f.add_trace(go.Scatter(x=w * 100, y=trad, name="Traditional: U-shape", line=dict(color=GRN, width=4)))
    f.update_layout(height=300, template="simple_white", xaxis_title="D/V (%)", yaxis_title="WACC (%)", font=dict(size=14),
                    legend=dict(orientation="h", y=1.18), margin=dict(t=30, b=40))
    return f


def fig_u():
    q = dict(rf=7.0, mrp=6.0, ba=1.0, t=0.25, model="Smooth curve", a=0.8, b=30.0, n=3.0, ladder=DEFAULT_LADDER, fixed_spread=False)
    g = np.linspace(0, 0.7, 141); d, _ = frame(q, g)
    i = int(d["WACC"].idxmin())
    f = go.Figure()
    f.add_trace(go.Scatter(x=g * 100, y=d["Ke"], name="Ke", line=dict(color=ORG, width=3)))
    f.add_trace(go.Scatter(x=g * 100, y=d["Kd after tax"], name="Kd × (1 − t)", line=dict(color="#5DADE2", width=3)))
    f.add_trace(go.Scatter(x=g * 100, y=d["WACC"], name="WACC", line=dict(color=NAVY, width=5)))
    f.add_trace(go.Scatter(x=[g[i] * 100], y=[d["WACC"][i]], mode="markers+text", marker=dict(size=16, color=GRN, symbol="star"),
                           text=[f"lowest ≈ {g[i]:.0%}"], textposition="bottom center", showlegend=False))
    f.update_layout(height=300, template="simple_white", xaxis_title="D/V (%)", yaxis_title="%", font=dict(size=14),
                    legend=dict(orientation="h", y=1.15), margin=dict(t=30, b=40), yaxis_range=[4, 22])
    return f


def concept_visual(i):
    if i == 0:
        svg(vis_capital_structure())
    elif i == 1:
        svg(vis_pizza())
    elif i == 2:
        de = st.slider("Move the debt: D/E", 0.0, 2.0, 1.0, 0.25, key="v_mm2")
        svg(vis_seesaw(de))
        st.plotly_chart(fig_mm2(), width="stretch", key="f_mm2")
    elif i == 3:
        de = st.slider("Add tadka (debt): D/E", 0.0, 2.0, 1.0, 0.25, key="v_beta")
        svg(vis_bowls(de))
    elif i == 4:
        svg(vis_tax_coins())
        D = st.slider("Permanent debt (₹ crore)", 0, 1000, 400, 50, key="v_tax")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Interest at 9%", f"₹{0.09 * D:,.0f} cr")
        k2.metric("Tax saved = interest × t", f"₹{0.25 * 0.09 * D:,.1f} cr")
        k3.metric("Real cost = interest × (1 − t)", f"₹{0.75 * 0.09 * D:,.1f} cr")
        k4.metric("PV of shield = t × D", f"₹{0.25 * D:,.0f} cr")
        st.caption("Tax saved + real cost = the interest. The saving adds value (t × D); the real cost is why WACC uses Kd × (1 − t).")
    elif i == 5:
        st.plotly_chart(fig_tradeoff(), width="stretch", key="f_to")
    elif i == 6:
        st.plotly_chart(fig_ni_noi(), width="stretch", key="f_ni")
    elif i == 7:
        svg(vis_ladder())
    else:
        st.plotly_chart(fig_u(), width="stretch", key="f_u")



def _arrow_row(items):
    cols_ = st.columns(len(items))
    for k, (txt, col) in enumerate(items):
        with cols_[k]:
            sticky(txt + ("" if k == len(items) - 1 else " <span style='float:right;font-size:1.6rem'>➜</span>"), col)


def mm2_explainer():
    st.markdown("<div class='pin-title'>📌 Why WACC stays at Ku (no tax): four small steps</div>", unsafe_allow_html=True)
    st.caption("Ku = the cost of capital with no debt (Shanti's 20% in the coin game).")
    _arrow_row([
        ("<b>Step 1.</b> Start with WACC:<br>(E/V) × Ke + (D/V) × Kd", "yel"),
        ("<b>Step 2.</b> Put in MM II:<br>Ke = Ku + (Ku − Kd) × D/E", "pink"),
        ("<b>Step 3.</b> (E/V) × (D/E) = D/V, so the extra bit of Ke becomes<br>(D/V) × (Ku − Kd)", "blue"),
        ("<b>Step 4.</b> The (D/V) × Kd pieces cancel:<br>(E/V + D/V) × Ku = <b>Ku</b>", "grn"),
    ])
    de = float(st.session_state.get("v_mm2", 1.0))
    ev, dv = 1 / (1 + de), de / (1 + de); ke = 20 + 10 * de
    c1, c2 = st.columns([1.3, 1])
    with c1:
        sticky(f"🪙 <b>Check with the coin game</b> (Ku 20%, Kd 10%, D/E = {de:.2f} from the slider above):<br>"
               f"Ke = 20% + (20% − 10%) × {de:.2f} = <b>{ke:.1f}%</b><br>"
               f"E/V = {ev:.3f}, D/V = {dv:.3f}<br>"
               f"WACC = {ev:.3f} × {ke:.1f}% + {dv:.3f} × 10% = <b>{ev * ke + dv * 10:.1f}%</b> = Ku<br>"
               "Move the slider: WACC stays 20% at every D/E.", "org", big=True)
    with c2:
        sticky("🍕 In words: the cheaper debt is <b>exactly cancelled</b> by the dearer equity. "
               "Same pizza, different slices.", "pink", big=True)
        sticky("⚠️ This is only without tax. Add tax and WACC falls below Ku: see concept 5.", "blue")


def tax_explainer():
    st.markdown("<div class='pin-title'>📌 Add tax: WACC drops below Ku</div>", unsafe_allow_html=True)
    sticky("Example: Ku = 12%, Kd = 8%, D/E = 0.5 (so E/V = ⅔ and D/V = ⅓), tax 25%.", "yel", big=True)
    _arrow_row([
        ("<b>Ke with tax</b><br>12% + (12% − 8%) × (1 − 0.25) × 0.5<br>= 12% + 1.5% = <b>13.5%</b>", "pink"),
        ("<b>Kd after tax</b><br>8% × (1 − 0.25) = <b>6%</b>", "blue"),
        ("<b>WACC</b><br>⅔ × 13.5% + ⅓ × 6%<br>= 9% + 2% = <b>11%</b>", "grn"),
    ])
    c1, c2 = st.columns(2)
    with c1:
        sticky("Without tax the same firm's WACC would be <b>12% = Ku</b>. With tax it's <b>11%</b>. "
               "The 1-point drop is the tax shield at work.", "org", big=True)
    with c2:
        sticky("🧾 Two different numbers come from the same interest:<br>"
               "• tax <b>saved</b> = interest × t (the tax shield)<br>"
               "• interest's <b>real cost</b> = interest × (1 − t), which is why WACC uses Kd × (1 − t)", "yel")


def concepts_tab():
    st.markdown(STICKY_CSS, unsafe_allow_html=True)
    st.markdown("<div class='pin-title'>📌 Capital structure on one pin board</div>", unsafe_allow_html=True)
    st.markdown("Nine ideas. Each has a picture, the idea on a sticky note, and the formula. Work through them in order, "
                "then try the **Practice problems** tab.")
    sticky("Debt changes <b>who</b> gets the coins. Taxes <b>add</b> a coin. Distress <b>takes one away</b>.", "org", big=True)
    sticky("🪙 The notes below borrow characters from the <b>coin game</b> (play it in the next tab): "
           "<b>Shanti</b> owns a shop with no loan (her return is Ku) · <b>Lata</b> owns an identical shop but borrowed (her return is Ke) · "
           "<b>Byaaj Bhai</b> is Lata's lender, paid first (Kd) · <b>Tax-a-lot Uncle</b> is the taxman · <b>Vakil Uncle</b> is the lawyer who arrives when a shop can't pay.", "grn")
    with st.expander("🔤 The symbols on this board (open me first)", expanded=False):
        G = [("Ku", "Cost of capital <b>with no debt</b> (unlevered). What investors want from the business itself. "
                    "Ku = Rf + βA × MRP. Coin game: Shanti's 20%.", "yel"),
             ("Ke", "Cost of <b>equity</b>: what owners want. Rises above Ku as debt rises. Coin game: Lata's 30%.", "org"),
             ("Kd", "Cost of <b>debt</b>: what lenders charge. After tax: Kd × (1 − t). Coin game: Byaaj Bhai's 10%.", "blue"),
             ("WACC", "(E/V) × Ke + (D/V) × Kd × (1 − t): the blended cost of all the money. Equals Ku without tax.", "grn"),
             ("D/E, D/V, E/V", "Debt ÷ equity; debt ÷ total value; equity ÷ total value. D/E = 1 means D/V = E/V = 50%.", "pink"),
             ("βA, βE", "Asset (unlevered) beta = business risk. Equity (levered) beta = business + debt risk.", "yel"),
             ("Rf, MRP, t", "Risk-free rate; market risk premium; tax rate. Interest × t = tax saved; interest × (1 − t) = the interest's real cost.", "blue"),
             ("V(unlevered), V(levered)", "Firm value without debt and with debt. With tax: V(levered) = V(unlevered) + t × D.", "org")]
        gc = st.columns(2)
        for k, (sym, txt, col) in enumerate(G):
            with gc[k % 2]:
                sticky(f"<b style='font-size:1.4rem'>{sym}</b><br>{txt}", col)
    for i, c in enumerate(CONCEPTS):
        with st.expander(c["t"], expanded=(i == 0)):
            sticky(c["plain"], "yel", big=True)
            left, right = st.columns([1.25, 1])
            with left:
                concept_visual(i)
            with right:
                sticky(c["analogy"], "pink")
                sticky("🇮🇳 " + c["india"], "grn")
                sticky("⚠️ " + c["trap"], "blue")
            for L in c["latex"]:
                st.latex(L)
            if i == 2:
                mm2_explainer()
            elif i == 4:
                tax_explainer()
    st.markdown("<div class='pin-title'>📌 Formula cheat sheet</div>", unsafe_allow_html=True)
    st.markdown("""
| Idea | Formula |
|---|---|
| MM I, no tax | V(levered) = V(unlevered) |
| MM II, no tax | Ke = Ku + (Ku − Kd) × D/E |
| MM I, with tax | V(levered) = V(unlevered) + t × D |
| MM II, with tax | Ke = Ku + (Ku − Kd)(1 − t) × D/E |
| Levered beta | βE = βA × [1 + (1 − t) × D/E] |
| WACC | (E/V) × Ke + (D/V) × Kd × (1 − t) |
| Cost of equity (CAPM) | Ke = Rf + β × MRP |
| Trade-off | V = V(unlevered) + PV(tax shield) − PV(distress) |
""")


# ------------------------------------------------------------------ coin game tab
COIN_COL = {"owner": "#F9C74F", "lender": "#90CAF9", "tax": "#BDBDBD", "lawyer": "#EF9A9A"}
ROUNDS = {
    "Round 1 · No tax": dict(
        setup="Two identical tea shops. <b>Chill Chai</b>: Shanti and Santosh put in ₹10 each, no loan. "
              "<b>Tension Tea Stall</b>: Lata puts in ₹10 and <b>Byaaj Bhai</b> lends ₹10 for 1 coin a year, paid first. "
              "Mausam Mama drops the <b>same</b> profit into both bowls.",
        years={"🌧️ Bad year (2 coins)": 2, "🌤️ Normal year (4 coins)": 4, "☀️ Boom year (6 coins)": 6},
        invest={"Shanti": 10, "Santosh": 10, "Lata": 10, "Byaaj Bhai": 10},
        predict=("Over the three years, which shop makes more coins in total?", ["Chill Chai", "Tension Tea Stall", "Same"], 2)),
    "Round 2 · Tax-a-lot Uncle": dict(
        setup="Both shops have doubled: profit <b>8 coins</b>. Byaaj Bhai now gets <b>2</b>, paid first. "
              "Then <b>Tax-a-lot Uncle</b> takes half of what's left: 'Aadha mera, beta.'",
        years={"🌤️ Normal year (8 coins)": 8},
        invest={"Shanti": 20, "Santosh": 20, "Lata": 20, "Byaaj Bhai": 20},
        predict=("Which shop's investors take home more coins in total?", ["Chill Chai", "Tension Tea Stall", "Same"], 1)),
    "Round 3 · Too much debt": dict(
        setup="Both shops are now ₹40. Chill Chai: Shanti and Santosh ₹20 each. Tension Tea: Lata only ₹10, "
              "Byaaj Bhai lends <b>₹30</b> for <b>3 coins</b> a year. No tax. If the shop can't pay, <b>Vakil Uncle</b> "
              "arrives: 'Pehle meri fees.'",
        years={"💥 Crash (2 coins)": 2, "🌧️ Bad (4 coins)": 4, "🌤️ Normal (8 coins)": 8, "☀️ Boom (12 coins)": 12},
        invest={"Shanti": 20, "Santosh": 20, "Lata": 10, "Byaaj Bhai": 30},
        predict=("In a crash year, who gets the first coin at Tension Tea Stall?", ["Lata", "Byaaj Bhai", "Vakil Uncle"], 2)),
}


def split(rnd, P):
    """Return (chill piles, tension piles) as lists of (name, coins, kind)."""
    if rnd.startswith("Round 1"):
        return ([("Shanti", P / 2, "owner"), ("Santosh", P / 2, "owner")],
                [("Byaaj Bhai", 1, "lender"), ("Lata", P - 1, "owner")])
    if rnd.startswith("Round 2"):
        return ([("Tax-a-lot Uncle", P / 2, "tax"), ("Shanti", P / 4, "owner"), ("Santosh", P / 4, "owner")],
                [("Byaaj Bhai", 2, "lender"), ("Tax-a-lot Uncle", (P - 2) / 2, "tax"), ("Lata", (P - 2) / 2, "owner")])
    if P >= 3:
        ten = [("Byaaj Bhai", 3, "lender"), ("Lata", P - 3, "owner")]
    else:
        ten = [("Vakil Uncle", 1, "lawyer"), ("Byaaj Bhai", P - 1, "lender"), ("Lata", 0, "owner")]
    return ([("Shanti", P / 2, "owner"), ("Santosh", P / 2, "owner")], ten)


def shop_svg(title, sub, piles):
    W, out, x = 560, [], 20
    out.append(f"<rect x='2' y='2' width='{W - 4}' height='236' rx='16' fill='#FFFDF5' stroke='#8D5524' stroke-width='3'/>")
    out.append(f"<text x='20' y='34' font-size='21' font-weight='bold' fill='#213F9A'>{title}</text>"
               f"<text x='20' y='56' font-size='14' fill='#5B6075'>{sub}</text>")
    n = max(1, len(piles))
    colw = (W - 40) / n
    for i, (name, c, kind) in enumerate(piles):
        cx0 = 20 + i * colw + colw / 2
        k = int(round(c))
        for j in range(k):
            r_, cidx = divmod(j, 3)
            cx = cx0 + (cidx - 1) * 42; cy = 172 - r_ * 42
            out.append(f"<circle cx='{cx:.0f}' cy='{cy}' r='19' fill='{COIN_COL[kind]}' stroke='#7a5c00' stroke-width='2.5'/>"
                       f"<text x='{cx:.0f}' y='{cy + 5}' text-anchor='middle' font-size='14' font-weight='bold' fill='#3a2a00'>₹1</text>")
        if k == 0:
            out.append(f"<text x='{cx0:.0f}' y='185' text-anchor='middle' font-size='26'>🫙</text>")
        out.append(f"<text x='{cx0:.0f}' y='214' text-anchor='middle' font-size='15' font-weight='bold' fill='#33384D'>{name}</text>"
                   f"<text x='{cx0:.0f}' y='231' text-anchor='middle' font-size='13' fill='#5B6075'>{c:g} coin{'s' if c != 1 else ''}</text>")
    return f"<svg viewBox='0 0 {W} 240' xmlns='http://www.w3.org/2000/svg' font-family='Arial'>{''.join(out)}</svg>"


def _trail(items):
    cols_ = st.columns(len(items))
    for k, (txt, col) in enumerate(items):
        with cols_[k]:
            sticky(txt, col)


def mm_says(rnd):
    if rnd.startswith("Round 1"):
        st.markdown("<div class='pin-title'>📐 What MM theory says: no tax (Modigliani–Miller, 1958)</div>", unsafe_allow_html=True)
        sticky("MM assume a perfect world: <b>no tax, no bankruptcy costs, everyone borrows on the same terms</b>. "
               "Round 1 is that world. Here is what the theory predicts, and the coins that prove it.", "yel", big=True)
        st.latex(r"\textbf{MM I:}\quad \text{V(levered)} = \text{V(unlevered)}")
        _trail([("🍕 <b>Theory:</b> value comes from the business, not the funding.<br><b>Coins:</b> Chill Chai's investors 12 coins = Tension Tea's investors 12 coins.", "grn"),
                ("<b>Why:</b> the loan only decides <b>who</b> gets the coins (Byaaj Bhai first, Lata the rest), not <b>how many</b> the shop earns.", "blue")])
        st.latex(r"\textbf{MM II:}\quad \text{Ke} = \text{Ku} + (\text{Ku} - \text{Kd}) \times \text{D/E}")
        _trail([("<b>Ku</b> = Shanti's return = <b>20%</b><br><b>Kd</b> = Byaaj Bhai's return = <b>10%</b><br><b>D/E</b> = ₹10 ÷ ₹10 = <b>1</b>", "yel"),
                ("<b>Ke</b> = 20% + (20% − 10%) × 1 = <b>30%</b><br>= Lata's average 3 coins on ₹10 ✓", "pink"),
                ("<b>WACC</b> = (E/V) × Ke + (D/V) × Kd<br>= ½ × 30% + ½ × 10% = <b>20% = Ku</b>", "grn")])
        st.latex(r"\textbf{Risk:}\quad \beta\text{E} = \beta\text{A} \times [1 + (1 - t) \times \text{D/E}] = \beta\text{A} \times [1 + (1 - 0) \times 1] = 2 \times \beta\text{A}")
        st.caption("The (1 − t) is always in the formula. Round 1 has no tax, so t = 0 and (1 − t) = 1. With 25% tax, the same debt would give βE = βA × [1 + 0.75 × 1] = 1.75 × βA.")
        _trail([("🌶️ <b>Theory:</b> with D/E = 1 the owner's beta doubles.<br><b>Coins:</b> Shanti's pile swings 2 (1 → 3); Lata's swings 4 (1 → 5); Byaaj Bhai's swings 0.", "org"),
                ("<b>So what MM says:</b> without tax, debt is <b>irrelevant</b> to value and to WACC. Cheap debt is exactly cancelled by dearer equity.", "blue")])
    elif rnd.startswith("Round 2"):
        st.markdown("<div class='pin-title'>📐 What MM theory says: with corporate tax (Modigliani–Miller, 1963)</div>", unsafe_allow_html=True)
        sticky("Relax one assumption: add <b>corporate tax</b>. Interest is paid before tax, so the shop with a loan pays less tax. "
               "MM's 1963 correction says that saving is real value.", "yel", big=True)
        st.latex(r"\textbf{MM I with tax:}\quad \text{V(levered)} = \text{V(unlevered)} + t \times \text{D}")
        _trail([("🧾 <b>Tax saved each year</b> = interest × t = 2 × 0.5 = <b>1 coin</b><br><b>Coins:</b> investors take home 5 vs 4.", "grn"),
                ("<b>Value of the shield</b> (permanent debt, discounted at Kd 10%): 1 ÷ 0.10 = <b>10 coins</b> = t × D = 0.5 × 20 ✓", "blue"),
                ("<b>The other side:</b> the 2 coins of interest really cost the shop 2 × (1 − 0.5) = 1 coin. Same interest: <b>t</b> is what's saved, <b>(1 − t)</b> is what's paid.", "pink")])
        st.latex(r"\textbf{MM II with tax:}\quad \text{Ke} = \text{Ku} + (\text{Ku} - \text{Kd})(1 - t) \times \text{D/E}")
        st.latex(r"\text{WACC} = (\text{E/V}) \times \text{Ke} + (\text{D/V}) \times \text{Kd} \times (1 - t) \;<\; \text{Ku}")
        _trail([("<b>With numbers</b> (Ku 12%, Kd 8%, D/E 0.5, t 25%):<br>Ke = 12% + 4% × 0.75 × 0.5 = <b>13.5%</b>", "yel"),
                ("WACC = ⅔ × 13.5% + ⅓ × 8% × 0.75<br>= 9% + 2% = <b>11%</b>, below Ku of 12%", "grn"),
                ("<b>So what MM says:</b> with tax, every rupee of debt adds t × D of value and WACC keeps falling. Taken literally: <b>borrow 100%</b>. That's Midland's puzzle 2.", "org")])
    else:
        st.markdown("<div class='pin-title'>📐 What MM leaves out: the cost of distress (the trade-off theory)</div>", unsafe_allow_html=True)
        sticky("Relax the second assumption: <b>bankruptcy has costs</b>. MM with tax says borrow forever; Round 3 shows why nobody does.", "yel", big=True)
        st.latex(r"\textbf{Trade-off:}\quad \text{V} = \text{V(unlevered)} + \text{PV(tax shield)} - \text{PV(distress costs)}")
        _trail([("⚖️ <b>Direct cost</b><br><b>Coins:</b> in the crash, Vakil Uncle takes 1 coin first. It leaves the investors entirely: Tension Tea's investors get 1, Chill Chai's get 2.", "pink"),
                ("💸 <b>Lenders charge more</b><br>Byaaj Bhai lost 2 coins in the crash, so next time he wants a higher rate: <b>Kd rises</b> as debt rises.", "blue"),
                ("🎢 <b>Owners carry even more risk</b><br>At D/E = 3 and no tax, βE = βA × [1 + (1 − 0) × 3] = 4 × βA <b>if the debt is risk-free</b>. Bad → boom year: Lata's coins go 1 → 9, 4× the shop's swing per ₹10. In the crash Byaaj Bhai shares the loss, so the debt isn't risk-free any more and the 4× becomes about 3.6×.", "org")])
        _trail([("<b>With numbers</b> (value with no debt ₹100 cr, tax 25%):<br>debt ₹60 cr → tax shield 0.25 × 60 = 15, distress cost 6<br>V = 100 + 15 − 6 = <b>₹109 cr</b>, the highest", "grn"),
                ("<b>So what the theory says:</b> borrow until one more rupee of debt adds as much distress cost as tax saving. "
                 "WACC is <b>U-shaped</b>: the optimum is a range, not 0% or 100%.", "yel")])
    with st.expander("📊 MM across the three rounds, side by side", expanded=False):
        st.markdown("""
| | Round 1 · No tax (MM 1958) | Round 2 · Tax (MM 1963) | Round 3 · Tax + distress (trade-off) |
|---|---|---|---|
| **Firm value** | V(levered) = V(unlevered) | V(levered) = V(unlevered) + t × D | V(unlevered) + PV(tax shield) − PV(distress) |
| **Ke** | Ku + (Ku − Kd) × D/E | Ku + (Ku − Kd)(1 − t) × D/E | rises faster; Kd rises too |
| **WACC** | = Ku at every debt level | falls as debt rises | falls, then rises (U-shape) |
| **Best debt** | doesn't matter | 100% (in theory) | a target range |
| **Coins** | 12 = 12 | 4 vs 5 | Vakil Uncle 1, Lata 0 |
""")


def coin_tab():
    st.markdown("<div class='pin-title'>📌 The coin game: Two Shops, One Business</div>", unsafe_allow_html=True)
    sticky("Same tea, same street, same customers. <b>Only the funding differs.</b> Play each round and watch who gets the coins.", "org", big=True)
    cast = [("☕ Shanti & Santosh", "Chill Chai owners. 'No loan, no tension.'", "grn"),
            ("🫖 Lata", "Tension Tea owner. 'Jo bacha, woh mera!'", "yel"),
            ("💰 Byaaj Bhai", "The lender, paid first. 'Bhai, byaaj pehle!'", "blue"),
            ("🌦️ Mausam Mama", "The economy. Nobody can negotiate with her.", "pink"),
            ("🧾 Tax-a-lot Uncle", "The taxman (Round 2). 'Aadha mera, beta.'", "org"),
            ("⚖️ Vakil Uncle", "The lawyer (Round 3). 'Pehle meri fees.'", "pink")]
    cc = st.columns(3)
    for i, (n, d, col) in enumerate(cast):
        with cc[i % 3]:
            sticky(f"<b>{n}</b><br>{d}", col)

    rnd = st.radio("Choose a round", list(ROUNDS), horizontal=True, key="cg_round")
    R = ROUNDS[rnd]
    sticky(R["setup"], "yel", big=True)
    log_key = "cg_log_" + rnd[:7]
    log = st.session_state.setdefault(log_key, [])

    q, opts, ans = R["predict"]
    pick = st.radio("✍️ Predict first: " + q, opts, index=None, key="cg_pred_" + rnd[:7], horizontal=True)

    st.markdown("**Mausam Mama, choose the year:**")
    bc = st.columns(len(R["years"]) + 2)
    for i, (lab, P) in enumerate(R["years"].items()):
        if bc[i].button(lab, key=f"cg_{rnd[:7]}_{P}"):
            log.append((lab, P)); st.rerun()
    if bc[-2].button("🎲 Surprise me", key=f"cg_{rnd[:7]}_rnd"):
        lab = list(R["years"])[np.random.default_rng().integers(len(R["years"]))]
        log.append((lab, R["years"][lab])); st.rerun()
    if bc[-1].button("↺ Reset", key=f"cg_{rnd[:7]}_reset"):
        st.session_state[log_key] = []; st.rerun()

    if not log:
        st.info("Pick a year to play.")
        return

    lab, P = log[-1]
    ch, te = split(rnd, P)
    st.markdown(f"#### Latest: {lab}")
    a, b = st.columns(2)
    with a:
        svg(shop_svg("☕ Chill Chai", "no loan", ch))
    with b:
        svg(shop_svg("🫖 Tension Tea Stall", "with a loan from Byaaj Bhai", te))
    if rnd.startswith("Round 3") and P < 3:
        sticky("💥 Default! The shop can't pay Byaaj Bhai's 3 coins. <b>Vakil Uncle takes the first coin</b>, "
               "Byaaj Bhai gets what's left, Lata gets nothing. Chill Chai just shares its 2 coins.", "pink", big=True)

    # ledger
    people = list(R["invest"])
    rows = []
    for (l_, P_) in log:
        c_, t_ = split(rnd, P_)
        d_ = {n: v for n, v, _ in c_ + t_}
        tc = sum(v for n, v, _ in c_ if n == "Tax-a-lot Uncle"); tt = sum(v for n, v, _ in t_ if n == "Tax-a-lot Uncle")
        nice = lambda v: int(v) if float(v).is_integer() else v
        rows.append({"Year": l_.split(" (")[0], "Profit": P_, **{n: nice(d_.get(n, 0)) for n in people},
                     "Tax · Chill Chai": nice(tc), "Tax · Tension Tea": nice(tt), "Vakil": nice(d_.get("Vakil Uncle", 0))})
    df_ = pd.DataFrame(rows)
    hide = {"Round 1": ["Tax · Chill Chai", "Tax · Tension Tea", "Vakil"], "Round 2": ["Vakil"],
            "Round 3": ["Tax · Chill Chai", "Tax · Tension Tea"]}[rnd[:7]]
    st.markdown("**Coin ledger** (every year you've played this round)")
    st.dataframe(df_.drop(columns=hide), hide_index=True, width="stretch")

    tot = df_[people].sum()
    chill_inv = tot["Shanti"] + tot["Santosh"]
    tens_inv = tot["Lata"] + tot["Byaaj Bhai"]
    n = len(df_)
    pl = lambda v: f"{v:g} coin" + ("" if v == 1 else "s")
    ks = st.columns(3)
    ks[0].metric("Chill Chai investors, total", pl(chill_inv))
    ks[1].metric("Tension Tea investors, total", pl(tens_inv))
    if rnd.startswith("Round 2"):
        ks[2].metric("Taxman, total", f"{df_['Tax · Chill Chai'].sum():g} + {df_['Tax · Tension Tea'].sum():g} coins")
    elif rnd.startswith("Round 3"):
        ks[2].metric("Vakil Uncle, total", pl(df_['Vakil'].sum()))

    if pick is not None:
        if opts.index(pick) == ans:
            st.success(f"Your prediction was right: {opts[ans]}.")
        else:
            st.error(f"The coins say: {opts[ans]}.")

    st.markdown("<div class='pin-title'>📌 What the coins showed</div>", unsafe_allow_html=True)
    if rnd.startswith("Round 1"):
        avg = {p_: df_[p_].mean() / R["invest"][p_] * 100 for p_ in people}
        sw = {p_: df_[p_].max() - df_[p_].min() for p_ in people}
        c1, c2, c3 = st.columns(3)
        with c1:
            sticky(f"🍕 <b>MM I.</b> Chill Chai's investors got {chill_inv:g} coins; Tension Tea's got {tens_inv:g}. "
                   "Debt changed <b>who</b> got the coins, not <b>how many</b>.", "yel")
        with c2:
            sticky(f"⚖️ <b>MM II.</b> Average return per ₹10: Shanti {avg['Shanti']:.0f}%, Byaaj Bhai {avg['Byaaj Bhai']:.0f}%, "
                   f"Lata {avg['Lata']:.0f}%. With all three years: Ke = 20% + (20% − 10%) × 1 = 30%, and "
                   "WACC = ½ × 30% + ½ × 10% = 20%.", "pink")
        with c3:
            sticky(f"🌶️ <b>Risk.</b> Swing so far: Shanti {sw['Shanti']:g}, Byaaj Bhai {sw['Byaaj Bhai']:g}, Lata {sw['Lata']:g}. "
                   "The lender takes none of the swing, so it all lands on Lata: her βE is double.", "blue")
        if n < 3 or set(df_["Profit"]) != {2, 4, 6}:
            st.caption("Play a bad, a normal and a boom year to see the full Round 1 result (12 = 12 coins, Lata 30%).")
    elif rnd.startswith("Round 2"):
        c1, c2 = st.columns(2)
        with c1:
            sticky(f"🪙 Each year: Chill Chai's investors get 4 coins, Tension Tea's get 5 (Byaaj Bhai 2 + Lata 3). "
                   "Tax-a-lot Uncle took one coin less, because <b>interest is paid before tax</b>.", "yel", big=True)
        with c2:
            sticky("🧾 Interest 2 coins, tax 50%. Two different numbers come from it:<br>"
                   "• <b>Tax saved (the tax shield)</b> = interest × t = 2 × 0.5 = <b>1 coin</b><br>"
                   "• <b>What the interest really costs the shop</b> = interest × (1 − t) = 2 × 0.5 = <b>1 coin</b><br>"
                   "At 50% tax they happen to be equal. At India's 25%: shield = 2 × 0.25 = 0.5 coin, "
                   "after-tax cost = 2 × 0.75 = 1.5 coins. That's why WACC uses <b>Kd × (1 − t)</b>, "
                   "and firm value adds <b>t × D</b>: V(levered) = V(unlevered) + t × D.", "grn", big=True)
        st.caption("50% tax is only so the coins divide evenly. India's corporate rate is about 25%.")
    else:
        lata = df_["Lata"]
        c1, c2 = st.columns(2)
        with c1:
            sticky(f"🎢 Lata's coins so far range from {lata.min():g} to {lata.max():g} on her ₹10. Between a bad and a boom year (Byaaj Bhai paid in full) "
                   "her share swings 4 times as much as the shop's per ₹10. Great in a boom (12 coins → 9 for Lata), brutal in a crash, where Byaaj Bhai also loses.", "yel")
        with c2:
            if (df_["Profit"] == 2).any():
                sticky("⚖️ <b>Distress.</b> In the crash, Vakil Uncle took a coin that <b>left the investors entirely</b>. "
                       "Too much debt shrinks the pie. Byaaj Bhai lost 2 coins, so next time he'll charge more.", "pink")
            else:
                sticky("Play a 💥 crash year to see what too much debt does.", "pink")
        sticky("V = V(unlevered) + PV(tax shield) − PV(distress costs). Borrow until one more rupee of debt adds as much "
               "distress cost as tax saving.", "org")
    mm_says(rnd)
    sticky("Debt changes <b>who</b> gets the coins. Taxes <b>add</b> a coin. Vakil Uncle <b>takes one away</b>.", "org", big=True)


# ------------------------------------------------------------------ real-life tab
REAL = [
    dict(name="TCS", tag="Almost no debt", color="grn", x=3,
         facts="Total debt of about zero, so D/E ≈ 0. Returns 80–100% of free cash flow to shareholders through dividends and buybacks.",
         asof="FY25–FY26", lesson="Very profitable, few physical assets: it funds itself from its own profits and never needs to borrow. "
         "Lenders also can't take people as security, so the trade-off theory agrees.",
         theory="Pecking order",
         src=[("Simply Wall St: TCS balance sheet", "https://simplywall.st/stocks/in/software/nse-tcs/tata-consultancy-services-shares/health"),
              ("Business Today: TCS payout policy (Jul 2025)", "https://www.businesstoday.in/amp/markets/stocks/story/tcs-dividend-over-rs-100000-crore-payout-in-3-years-whats-next-483969-2025-07-10")]),
    dict(name="Tata Motors (auto business)", tag="Paid its debt down", color="blue", x=20,
         facts="Net automotive debt of about ₹16,000 cr in FY24 turned into net cash of about ₹1,000 cr in FY25: the auto business became net debt-free.",
         asof="FY25 results, May 2025 (before the demerger)", lesson="A cyclical, capital-heavy business learned how costly heavy debt is in a downturn and moved "
         "back to the safe side of the curve. Announcing 'debt-free' was also a signal of health.",
         theory="Signalling",
         src=[("Automotive World: Tata Motors Q4 FY25 results", "https://www.automotiveworld.com/news-releases/tata-motors-consolidated-q4-fy25-results/"),
              ("Mobility Outlook: FY24 net auto debt", "https://www.mobilityoutlook.com/news/tata-motors-to-become-net-automotive-debt-free-on-consolidated-basis-in-fy25/")]),
    dict(name="Reliance Industries", tag="Planned, moderate debt", color="yel", x=50,
         facts="Gross debt ₹3,74,421 cr, cash ₹2,49,704 cr, so net debt ₹1,24,717 cr: about 0.6× EBITDA, while spending ₹1,44,271 cr a year on capex.",
         asof="31 March 2026", lesson="Large in rupees, small relative to earnings. It borrows to fund growth and keeps leverage well inside the safe zone. "
         "Gross vs net debt is the same point as in the Tata Power class.",
         theory="Trade-off",
         src=[("RIL Q4 FY26 media release (24 Apr 2026)", "https://www.ril.com/sites/default/files/2026-04/24042026_Media_Release_RIL_Q4_FY2025-26_Financial_and_Operational_Performance.pdf")]),
    dict(name="Tata Power", tag="Regulated, asset-heavy", color="org", x=62,
         facts="Net debt of about ₹56,122 cr against a much larger market value of equity: net D/E of roughly 0.5.",
         asof="Figures used in the cost of capital class", lesson="Steady, regulated cash flows and physical plants can safely carry more debt. "
         "That is exactly what the trade-off theory predicts for utilities.",
         theory="Trade-off", src=[]),
    dict(name="Vodafone Idea", tag="Past the optimum", color="pink", x=128,
         facts="Total debt about ₹2.02 lakh cr (mostly deferred spectrum and AGR dues; only ~₹1,542 cr bank loans) and negative equity. "
               "AGR dues were finalised at ₹64,046 cr in April 2026, payable from FY32 to FY41.",
         asof="Sept 2025 debt; April 2026 AGR decision", lesson="Vakil Uncle at full scale: banks hesitate to lend, the company struggles to invest enough to compete, "
         "and owners hold almost nothing. Survival has depended on government relief.",
         theory="Financial distress",
         src=[("Angel One: Vi debt as of Sept 2025", "https://www.angelone.in/news/market-updates/vodafone-idea-seeks-agr-dues-resolution-and-funding-amid-78-500-crore-liability"),
              ("Business Today: DoT trims AGR dues (Apr 2026)", "https://www.businesstoday.in/latest/corporate/story/rs23649-crore-relief-dot-trims-vodafone-ideas-agr-dues-allows-staggered-payment-till-fy41-528338-2026-04-30")]),
    dict(name="Jet Airways", tag="Distress ended the business", color="blue", x=148,
         facts="Grounded in April 2019 under heavy debt.", asof="2019",
         lesson="Indirect distress costs came first: passengers stopped booking long before the planes stopped flying, "
         "suppliers wanted cash upfront and staff left.",
         theory="Financial distress", src=[]),
]


def fig_real():
    d = np.linspace(0, 160, 161); ts = 0.25 * d; dc = 30 * (d / 160) ** 2.6; v = 200 + ts - dc
    f = go.Figure()
    f.add_trace(go.Scatter(x=d, y=v, line=dict(color=NAVY, width=5), name="Firm value", hoverinfo="skip"))
    cols = {"grn": "#2E7D32", "blue": "#1565C0", "yel": "#F9A825", "org": "#EF6C00", "pink": "#C2185B"}
    offs = [(45, 35), (-60, -45), (-80, -40), (55, 45), (-40, -50), (20, -55)]
    for i, c in enumerate(REAL):
        y = float(np.interp(c["x"], d, v))
        f.add_trace(go.Scatter(x=[c["x"]], y=[y], mode="markers", marker=dict(size=16, color=cols[c["color"]], line=dict(color="white", width=2)),
                               showlegend=False, hovertext=c["tag"], hoverinfo="text"))
        f.add_annotation(x=c["x"], y=y, text=f"<b>{c['name'].split(' (')[0]}</b>", showarrow=True, ax=offs[i][0], ay=offs[i][1],
                         font=dict(size=14, color="#33384D"), arrowcolor="#5B6075", bgcolor="rgba(255,255,255,0.85)")
    f.add_vrect(x0=0, x1=40, fillcolor="#E6F4EC", opacity=0.5, line_width=0, layer="below", annotation_text="room to borrow", annotation_position="top left")
    f.add_vrect(x0=110, x1=160, fillcolor="#FBECEE", opacity=0.6, line_width=0, layer="below", annotation_text="past the optimum", annotation_position="top right")
    f.update_layout(height=380, template="simple_white", xaxis_title="More debt relative to what the business can carry →",
                    yaxis_title="Firm value", font=dict(size=14), margin=dict(t=40, b=40),
                    xaxis=dict(showticklabels=False), yaxis=dict(showticklabels=False))
    return f


def real_tab():
    st.markdown("<div class='pin-title'>📌 Capital structure in real life</div>", unsafe_allow_html=True)
    sticky("Debt isn't good or bad. It depends on whether the <b>business can carry it</b>.", "org", big=True)
    st.plotly_chart(fig_real(), width="stretch", key="f_real")
    st.caption("Positions on the curve are illustrative, to show where each company sits in the trade-off story. They are not calculated values.")
    for i in range(0, len(REAL), 2):
        cols_ = st.columns(2)
        for j, c in enumerate(REAL[i:i + 2]):
            with cols_[j]:
                k = i + j
                sticky(f"<b style='font-size:1.45rem'>{c['name']}</b><br><i>{c['tag']}</i><br><br>{c['facts']}"
                       f"<br><span style='font-size:0.95rem;color:#5B6075'>As of: {c['asof']}</span>", c["color"], big=True)
                opts = ["Pecking order", "Trade-off", "Financial distress", "Signalling"]
                pick = st.radio(f"Which idea best explains {c['name'].split(' (')[0]}?", opts, index=None, key=f"rl{k}", horizontal=True)
                if pick is not None:
                    if pick == c["theory"]:
                        st.success(f"Yes: {c['theory']}.")
                    else:
                        st.error(f"Closer to **{c['theory']}**.")
                    sticky("💡 " + c["lesson"], "yel")
                if c["src"]:
                    st.markdown("Sources: " + " · ".join(f"[{t}]({u})" for t, u in c["src"]))
    st.markdown("<div class='pin-title'>📌 The pattern</div>", unsafe_allow_html=True)
    st.markdown("""
| Company type | Typical debt | Idea that explains it |
|---|---|---|
| Cash-rich, few physical assets (IT services) | Almost none | Pecking order |
| Stable, asset-heavy (utilities, Reliance) | Moderate to high, but planned | Trade-off with a target |
| Cyclical (autos) | Paid down in good times | Distress costs and signalling |
| Overstretched (Vodafone Idea, Jet Airways) | Past the optimum | Financial distress, agency |
""")
    sticky("⚠️ These figures change every quarter. Check the latest annual report or results release before quoting them.", "blue")


# ------------------------------------------------------------------ practice problems
def stepper(key, steps):
    n = st.session_state.get(key, 0)
    for i in range(min(n, len(steps))):
        sticky(f"<b>Step {i + 1}.</b> {steps[i]}", ["blue", "grn", "pink", "yel"][i % 4])
    c1, c2, c3 = st.columns([1, 1, 4])
    if n < len(steps):
        if c1.button("Show next step", key=key + "_n"):
            st.session_state[key] = n + 1; st.rerun()
        if c2.button("Show all", key=key + "_a"):
            st.session_state[key] = len(steps); st.rerun()
    elif c1.button("Hide solution", key=key + "_r"):
        st.session_state[key] = 0; st.rerun()


def checker(key, label, correct, tol, unit="%"):
    v = st.number_input(label, value=None, step=0.01, format="%.2f", key=key, placeholder="Your answer")
    if v is not None:
        if abs(v - correct) <= tol:
            st.success(f"Correct: {correct:,.2f}{unit}")
        else:
            st.error("Not yet. Try again, or reveal the steps below.")


def sticky_md(text, color="yel"):
    sticky(text.replace("\n\n", "<br><br>"), color, big=True)


def practice_tab():
    st.markdown("<div class='pin-title'>📌 Practice problems</div>", unsafe_allow_html=True)
    sticky("✏️ Try each one first. Type your answer to check it, then reveal the solution <b>one step at a time</b>.", "org")
    probs = st.tabs(["1 · MM no tax", "2 · MM with tax", "3 · Beta", "4 · Tax shield", "5 · Trade-off",
                     "6 · Optimal WACC", "7 · EBIT–EPS", "🎲 New problem", "✅ Quick quiz"])

    with probs[0]:
        sticky_md("**Two firms, same business.** Each earns EBIT of ₹100 crore a year forever. No taxes. "
                    "Firm U has no debt, so its cost of capital is Ku = 10% (Ku = cost of capital with no debt). Firm L has ₹400 crore of debt at 6%.\n\n"
                    "(a) Value of each firm? (b) Firm L's cost of equity? (c) Firm L's WACC?")
        checker("p1", "Your answer to (b), Firm L's Ke (%)", 12.67, 0.05)
        stepper("s1", [
            "V(unlevered) = EBIT ÷ Ku = 100 ÷ 0.10 = **₹1,000 crore**.",
            "MM I (no tax): V(levered) = V(unlevered) = **₹1,000 crore**. Equity of L = 1,000 − 400 = **₹600 crore**.",
            "Cash to L's owners = EBIT − interest = 100 − (6% × 400 = 24) = ₹76 crore. Ke = 76 ÷ 600 = **12.67%**.",
            "Check with MM II: Ke = 10% + (10% − 6%) × 400/600 = 10% + 2.67% = **12.67%** ✓",
            "WACC = (E/V) × Ke + (D/V) × Kd = 600/1,000 × 12.67% + 400/1,000 × 6% = 7.60% + 2.40% = **10%** = Ku. Debt changed the slices, not the pizza.",
        ])

    with probs[1]:
        sticky_md("**Add taxes.** Same business: EBIT ₹100 crore forever, Ku = 10%, now with tax at 25%. "
                    "Firm L has ₹300 crore of permanent debt at 6%.\n\n"
                    "(a) V(unlevered)? (b) V(levered) and L's equity? (c) L's Ke? (d) L's WACC?")
        checker("p2", "Your answer to (d), WACC (%)", 9.09, 0.05)
        stepper("s2", [
            "V(unlevered) = EBIT × (1 − t) ÷ Ku = 75 ÷ 0.10 = **₹750 crore**.",
            "Tax shield = t × D = 0.25 × 300 = ₹75 crore. V(levered) = 750 + 75 = **₹825 crore**. Equity = 825 − 300 = **₹525 crore**.",
            "D/E = 300 ÷ 525 = 0.571. Ke = 10% + (10% − 6%) × 0.75 × 0.571 = 10% + 1.71% = **11.71%**.",
            "Kd after tax = Kd × (1 − t) = 6% × 0.75 = 4.5% (the real cost of debt once the tax saving is counted). WACC = (E/V) × Ke + (D/V) × Kd × (1 − t) = 525/825 × 11.71% + 300/825 × 4.5% = 7.45% + 1.64% = **9.09%**.",
            "Check: V(levered) = EBIT × (1 − t) ÷ WACC = 75 ÷ 0.0909 = ₹825 crore ✓. With taxes, debt lowers WACC from 10% to 9.09%.",
        ])

    with probs[2]:
        sticky_md("**Borrowing a beta.** A listed competitor has an equity beta of 1.50 and D/E of 0.8. Tax 25%. "
                    "Your firm plans D/E of 0.5. Rf = 7%, MRP = 6%.\n\n(a) Asset beta? (b) Your equity beta? (c) Your Ke?")
        checker("p3", "Your answer to (c), Ke (%)", 14.73, 0.05)
        stepper("s3", [
            "Unlever the competitor: βA = βE ÷ [1 + (1 − t) × D/E] = 1.50 ÷ [1 + 0.75 × 0.8] = 1.50 ÷ 1.60 = **0.9375**. This is pure business risk.",
            "Relever at your D/E: βE = βA × [1 + (1 − t) × D/E] = 0.9375 × [1 + 0.75 × 0.5] = 0.9375 × 1.375 = **1.289**.",
            "Ke = Rf + β × MRP = 7% + 1.289 × 6% = **14.73%**.",
            "Why it matters: using the competitor's 1.50 directly would give Ke = 16%, overstating your cost because their debt is higher.",
        ])

    with probs[3]:
        sticky_md("**Value of the tax shield.** A company borrows ₹500 crore at 9%. Tax 25%.\n\n"
                    "(a) Annual tax saving? (b) PV if the debt is permanent? (c) PV if it's repaid after 5 years (discount at 9%)?")
        checker("p4", "Your answer to (b), PV (₹ crore)", 125.0, 0.5, " crore")
        stepper("s4", [
            "Interest = 9% × 500 = ₹45 crore. Tax saved = interest × t = 25% × 45 = **₹11.25 crore a year**. (The other side: the interest really costs 45 × (1 − 0.25) = ₹33.75 crore.)",
            "Permanent debt: PV = 11.25 ÷ 0.09 = **₹125 crore**, which is t × D = 0.25 × 500 ✓.",
            "5-year debt: PV = 11.25 × [1 − 1.09⁻⁵] ÷ 0.09 = 11.25 × 3.890 = **₹43.76 crore**.",
            "Lesson: t × D assumes the debt is permanent. Temporary debt is worth much less.",
        ])

    with probs[4]:
        sticky_md("**Trade-off.** An all-equity firm is worth ₹200 crore. Tax 25% (permanent debt, so PV tax shield = t × D).")
        st.dataframe(pd.DataFrame({"Debt (₹ cr)": [0, 40, 80, 120, 160], "PV distress costs (₹ cr)": [0, 1, 5, 14, 30]}),
                     hide_index=True)
        st.markdown("Which debt level maximises firm value?")
        checker("p5", "Your answer: best debt level (₹ crore)", 120, 0.5, " crore")
        stepper("s5", [
            "PV tax shield = 0.25 × D: 0, 10, 20, 30, 40.",
            "V = 200 + tax shield − distress: 200, 209, 215, **216**, 210.",
            "Best: **₹120 crore of debt** (V = ₹216 crore).",
            "Marginal view: 80 → 120 adds 10 of tax shield and 9 of distress (+1). 120 → 160 adds 10 and 16 (−6). Stop at 120.",
        ])

    with probs[5]:
        rf_, mrp_, ba_, t_ = 6.5, 6.0, 0.9, 0.25
        lad = [(0, "AAA", 7.2), (20, "AA", 7.6), (40, "BBB", 9.3), (60, "BB", 12.0)]
        rows = []
        for w, r_, kd in lad:
            w_ = w / 100; de = w_ / (1 - w_); be = ba_ * (1 + (1 - t_) * de); ke = rf_ + be * mrp_
            rows.append((w, r_, de, be, ke, kd, kd * (1 - t_), (1 - w_) * ke + w_ * kd * (1 - t_)))
        best = min(rows, key=lambda x: x[7])
        sticky_md(f"**Find the optimal mix.** Asset beta {ba_}, Rf {rf_}%, MRP {mrp_}%, tax 25%. "
                    "Expected rating and pre-tax Kd at each debt level:")
        st.dataframe(pd.DataFrame({"D/V": [f"{r[0]}%" for r in rows], "Rating": [r[1] for r in rows],
                                   "Kd pre-tax": [f"{r[5]:.1f}%" for r in rows]}), hide_index=True)
        checker("p6", "Your answer: lowest WACC (%)", round(best[7], 2), 0.05)
        stepper("s6", [
            "D/E at each level = (D/V) ÷ (E/V): " + ", ".join(f"{r[2]:.3f}" for r in rows) + ".",
            "Equity beta = 0.9 × [1 + 0.75 × D/E]: " + ", ".join(f"{r[3]:.3f}" for r in rows) + ".",
            "Ke = 6.5% + βE × 6%: " + ", ".join(f"{r[4]:.2f}%" for r in rows) + ".",
            "Kd after tax = Kd × 0.75: " + ", ".join(f"{r[6]:.2f}%" for r in rows) + ".",
            "WACC = (E/V) × Ke + (D/V) × Kd × (1 − t): " + ", ".join(f"{r[0]}% → **{r[7]:.2f}%**" for r in rows) + ".",
            f"Lowest WACC: **{best[7]:.2f}% at {best[0]}% debt** ({best[1]}). Beyond that, the rating drop makes debt and equity both dearer.",
        ])

    with probs[6]:
        sticky_md("**EBIT–EPS.** A company with 20 crore shares and no debt needs ₹200 crore. "
                    "Plan A: issue 10 crore shares at ₹20. Plan B: borrow ₹200 crore at 10%. Tax 25%.\n\n"
                    "(a) At what EBIT are the two plans' EPS equal? (b) EPS under each plan if EBIT is ₹100 crore?")
        checker("p7", "Your answer to (a), indifference EBIT (₹ crore)", 60, 0.5, " crore")
        stepper("s7", [
            "EPS(A) = EBIT × 0.75 ÷ 30 crore shares. EPS(B) = (EBIT − 20) × 0.75 ÷ 20 crore shares.",
            "Set equal: EBIT ÷ 30 = (EBIT − 20) ÷ 20 → 20·EBIT = 30·EBIT − 600 → **EBIT = ₹60 crore** (EPS = ₹1.50 under both).",
            "At EBIT ₹100 crore: EPS(A) = 75 ÷ 30 = **₹2.50**; EPS(B) = 60 ÷ 20 = **₹3.00**. Debt wins above ₹60 crore.",
            "Caution: higher EPS isn't higher value. Plan B's EPS is also riskier, so Ke rises (MM II).",
        ])

    with probs[7]:
        sticky_md("**A fresh MM-with-tax problem every time.** Answer, check, then reveal the steps.")
        new = st.button("🎲 New problem")
        st.caption("Ku = cost of capital with no debt · Kd = cost of debt · Ke = cost of equity")
        if new or "rnd" not in st.session_state:
            rng = np.random.default_rng()
            ku = float(rng.choice(np.arange(10, 16.5, 0.5))); kd = float(rng.choice(np.arange(5, ku - 2 + 0.01, 0.5)))
            st.session_state.rnd = dict(ku=ku, kd=kd, de=float(rng.choice([0.25, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5])),
                                        t=float(rng.choice([20, 25, 30])))
            for k in ("rk1", "rk2", "srnd"):
                st.session_state.pop(k, None)
        q = st.session_state.rnd
        ke = q["ku"] + (q["ku"] - q["kd"]) * (1 - q["t"] / 100) * q["de"]
        ev, dv = 1 / (1 + q["de"]), q["de"] / (1 + q["de"])
        wacc = ev * ke + dv * q["kd"] * (1 - q["t"] / 100)
        sticky_md(f"Ku = **{q['ku']:.1f}%**, Kd = **{q['kd']:.1f}%**, D/E = **{q['de']}**, tax = **{q['t']:.0f}%**. "
                    "Find (a) Ke and (b) WACC.")
        c1, c2 = st.columns(2)
        with c1: checker("rk1", "(a) Ke (%)", ke, 0.05)
        with c2: checker("rk2", "(b) WACC (%)", wacc, 0.05)
        stepper("srnd", [
            f"Ke = Ku + (Ku − Kd)(1 − t) × D/E = {q['ku']:.1f}% + ({q['ku']:.1f}% − {q['kd']:.1f}%) × {1 - q['t'] / 100:.2f} × {q['de']} = **{ke:.2f}%**.",
            f"Weights: E/V = 1 ÷ (1 + D/E) = 1 ÷ (1 + {q['de']}) = {ev:.3f}; D/V = D/E ÷ (1 + D/E) = {dv:.3f}.",
            f"Kd after tax = {q['kd']:.1f}% × {1 - q['t'] / 100:.2f} = {q['kd'] * (1 - q['t'] / 100):.2f}%.",
            f"WACC = (E/V) × Ke + (D/V) × Kd × (1 − t) = {ev:.3f} × {ke:.2f}% + {dv:.3f} × {q['kd'] * (1 - q['t'] / 100):.2f}% = **{wacc:.2f}%** "
            f"(below Ku of {q['ku']:.1f}%: that's the tax shield).",
        ])

    with probs[8]:
        quiz = [
            ("Without taxes, a firm swaps equity for cheaper debt. Its WACC…", ["Falls", "Stays the same", "Rises"], 1,
             "MM II: Ke rises just enough to cancel the cheaper debt."),
            ("Debt makes which beta rise?", ["Asset beta", "Equity beta", "Both"], 1,
             "The business is no riskier (asset beta unchanged); the owners' share is (equity beta rises)."),
            ("The interest tax shield on permanent debt D is worth…", ["t × Interest", "t × D", "D × Kd"], 1,
             "PV = t × Kd × D ÷ Kd = t × D."),
            ("Which theory best explains why very profitable firms often have low debt?", ["Trade-off", "Pecking order", "NI approach"], 1,
             "They fund themselves from retained profits first."),
            ("If Kd is held fixed as debt rises, the model says…", ["An optimum exists", "Borrow as much as possible", "Debt doesn't matter"], 1,
             "With taxes and no rising credit cost, WACC falls forever. The rising spread creates the optimum."),
        ]
        score = 0
        for i, (q_, opts, ans, why) in enumerate(quiz):
            pick = st.radio(f"**Q{i + 1}.** {q_}", opts, index=None, key=f"qz{i}")
            if pick is not None:
                if opts.index(pick) == ans:
                    st.success("Correct. " + why); score += 1
                else:
                    st.error(f"Not quite: the answer is **{opts[ans]}**. " + why)
        st.markdown(f"**Score: {score} / {len(quiz)}**")


# ------------------------------------------------------------------ sidebar
st.sidebar.title("⚖️ Inputs")
preset = st.sidebar.selectbox("Start from", ["Classroom illustration", "Stable utility (power, roads)",
                                            "Volatile tech / startup", "Custom"])
P = {"Classroom illustration": dict(rf=7.0, mrp=6.0, ba=1.0, t=25, a=0.8, b=30.0, n=3.0),
     "Stable utility (power, roads)": dict(rf=7.0, mrp=6.0, ba=0.6, t=25, a=0.7, b=12.0, n=3.0),
     "Volatile tech / startup": dict(rf=7.0, mrp=6.0, ba=1.4, t=25, a=1.5, b=80.0, n=3.0),
     "Custom": dict(rf=7.0, mrp=6.0, ba=1.0, t=25, a=0.8, b=30.0, n=3.0)}[preset]

st.sidebar.subheader("Business and market")
rf = st.sidebar.number_input("Risk-free rate, Rf (%)", 0.0, 20.0, P["rf"], 0.1, key=f"rf{preset}")
mrp = st.sidebar.number_input("Market risk premium (%)", 0.0, 15.0, P["mrp"], 0.1, key=f"mrp{preset}")
ba = st.sidebar.number_input("Asset (unlevered) beta", 0.1, 3.0, P["ba"], 0.05, key=f"ba{preset}")
t = st.sidebar.slider("Tax rate (%)", 0, 45, P["t"], 1, key=f"t{preset}") / 100

st.sidebar.subheader("How lenders price debt")
model = st.sidebar.radio("Spread model", ["Smooth curve", "Rating ladder"], horizontal=True)
p = dict(rf=rf, mrp=mrp, ba=ba, t=t, model=model, a=P["a"], b=P["b"], n=P["n"], ladder=DEFAULT_LADDER)
if model == "Smooth curve":
    st.sidebar.latex(r"\text{spread} = a + b \times (\text{D/V})^{n}")
    p["a"] = st.sidebar.number_input("a: spread with no debt (%)", 0.0, 10.0, P["a"], 0.1, key=f"a{preset}")
    p["b"] = st.sidebar.number_input("b: steepness", 0.0, 500.0, P["b"], 1.0, key=f"b{preset}")
    p["n"] = st.sidebar.number_input("n: curvature", 1.0, 6.0, P["n"], 0.5, key=f"n{preset}")
else:
    st.sidebar.caption("Edit the bands: each rating applies up to its debt ratio.")
    p["ladder"] = st.sidebar.data_editor(DEFAULT_LADDER, hide_index=True, num_rows="fixed", key="ladder")
wmax = st.sidebar.slider("Highest debt ratio to search (%)", 30, 90, 80, 5) / 100
p["fixed_spread"] = st.sidebar.toggle("Hold the spread fixed (Midland's debt dial)", value=False,
                                      help="Lenders charge the same spread at any debt level, as in Midland's spreadsheet.")

# ------------------------------------------------------------------ compute
w_star, opt, Ku, method = optimise(p, wmax)
grid = np.linspace(0, wmax, 401)
df, _ = frame(p, grid)

# ------------------------------------------------------------------ header
st.title("Capital Structure")
st.markdown("<div style='font-size:1.15rem;color:#B05C1A;font-weight:600;margin-top:-12px'>Dr. Shalini Velappan · IIM Tiruchirappalli</div>", unsafe_allow_html=True)
st.markdown(STICKY_CSS, unsafe_allow_html=True)
st.markdown("Concepts, the coin game, real companies, and a tool that finds the debt level where **WACC stops falling**.")

tabs = st.tabs(["📘 Learn the concepts", "🪙 Coin game", "🏢 In real life", "📉 Find the minimum", "⚖️ Why: the trade-off", "📋 Table", "🔁 Sensitivity", "📐 The maths", "✏️ Practice problems", "🎓 Classroom"])

# ------------------------------------------------------------------ concepts tab
with tabs[0]:
    concepts_tab()

# ------------------------------------------------------------------ coin game tab
with tabs[1]:
    coin_tab()

# ------------------------------------------------------------------ real-life tab
with tabs[2]:
    real_tab()

# ------------------------------------------------------------------ tab 1
with tabs[3]:
    c = st.columns(5)
    c[0].metric("Optimal debt ratio (D/V)", f"{w_star:.1%}")
    c[1].metric("Minimum WACC", f"{opt['WACC']:.2f}%", f"{opt['WACC'] - Ku:+.2f} pts vs no debt", delta_color="inverse")
    c[2].metric("WACC with no debt (Ku)", f"{Ku:.2f}%", help="Ku = Rf + βA × MRP: the cost of capital if the firm had no debt at all.")
    c[3].metric("Ke at optimum", f"{opt['Ke']:.2f}%", f"equity beta {opt['Equity beta']:.2f}", delta_color="off")
    lab = ladder_rating(w_star, p["ladder"]) if model == "Rating ladder" else f"spread {opt['Spread']:.2f}%"
    c[4].metric("Kd at optimum (pre-tax)", f"{opt['Kd']:.2f}%", lab, delta_color="off")

    if p["fixed_spread"]:
        sticky(f"📌 With the spread held fixed, WACC falls all the way to the edge of the search ({wmax:.0%} debt). "
               f"This is Midland's debt dial: it counts the tax shield but not the rising cost of distress, so it says "
               f"<b>borrow forever</b>. Switch the toggle off to see the optimum appear.", "org", big=True)
    elif w_star >= wmax - 1e-3:
        sticky("📌 The optimum is at the edge of the search range: the tax benefit still beats the credit cost. "
               "Make the spread steeper or widen the search range.", "org", big=True)
    else:
        near = df[df["WACC"] <= opt["WACC"] + 0.10]
        sticky(f"📌 Lowest WACC at <b>{w_star:.1%}</b> debt ({opt['WACC']:.2f}%), found by {method}. "
               f"The bottom is flat: anywhere from <b>{near['w'].min():.0%} to {near['w'].max():.0%}</b> is within 0.1 point, "
               f"so set a target <b>range</b>, not a point.", "grn", big=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.w * 100, y=df.Ke, name="Ke (cost of equity)", line=dict(color=ORG, width=3)))
    fig.add_trace(go.Scatter(x=df.w * 100, y=df["Kd after tax"], name="Kd after tax", line=dict(color=GREY, width=3, dash="dot")))
    fig.add_trace(go.Scatter(x=df.w * 100, y=df.WACC, name="WACC", line=dict(color=NAVY, width=5)))
    fig.add_trace(go.Scatter(x=[w_star * 100], y=[opt["WACC"]], mode="markers+text", name="Minimum",
                             marker=dict(color=GRN, size=16, symbol="star"),
                             text=[f"  {w_star:.0%} debt, {opt['WACC']:.2f}%"], textposition="bottom right",
                             textfont=dict(size=15, color=GRN)))
    fig.update_layout(height=520, xaxis_title="Debt ratio, D/V (%)", yaxis_title="Cost (%)", template="simple_white",
                      legend=dict(orientation="h", y=1.08), font=dict(size=15), margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    n1, n2, n3 = st.columns(3)
    with n1: sticky("🟠 <b>Ke rises</b> because debt makes the owners' share riskier: βE goes up.", "org")
    with n2: sticky("🔵 <b>Kd rises</b> because the rating falls and lenders charge a wider spread.", "blue")
    with n3: sticky("⭐ <b>WACC first falls</b> (the tax shield wins), <b>then rises</b> (credit costs win). The star is the bottom.", "yel")

# ------------------------------------------------------------------ tab 2
with tabs[4]:
    l, r = st.columns(2)
    with l:
        st.markdown("<div class='pin-title'>📌 Benefit vs cost, in WACC points</div>", unsafe_allow_html=True)
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=df.w * 100, y=df["Tax benefit"], name="Tax benefit  t × Ku × (D/V)", line=dict(color=GRN, width=4)))
        f2.add_trace(go.Scatter(x=df.w * 100, y=df["Credit cost"], name="Credit cost  (1 − t) × (D/V) × spread", line=dict(color=RED, width=4)))
        f2.add_trace(go.Scatter(x=df.w * 100, y=df["Tax benefit"] - df["Credit cost"], name="Net saving = Ku − WACC",
                                line=dict(color=NAVY, width=4, dash="dash")))
        f2.add_vline(x=w_star * 100, line_color=GRN, line_dash="dot")
        f2.update_layout(height=430, xaxis_title="Debt ratio (%)", yaxis_title="WACC points", template="simple_white",
                         legend=dict(orientation="h", y=1.15), font=dict(size=14))
        st.plotly_chart(f2, width="stretch")
    with r:
        st.markdown("<div class='pin-title'>📌 Marginal benefit = marginal cost</div>", unsafe_allow_html=True)
        g = df.w.to_numpy()
        mb = np.full_like(g, t * Ku)
        mc = np.gradient(df["Credit cost"].to_numpy(), g)
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=g * 100, y=mb, name="Marginal tax benefit  t × Ku", line=dict(color=GRN, width=4)))
        f3.add_trace(go.Scatter(x=g * 100, y=mc, name="Marginal credit cost", line=dict(color=RED, width=4)))
        f3.add_vline(x=w_star * 100, line_color=GRN, line_dash="dot",
                     annotation_text=f"optimum {w_star:.0%}", annotation_position="top")
        f3.update_layout(height=430, xaxis_title="Debt ratio (%)", yaxis_title="% per unit of D/V", template="simple_white",
                         legend=dict(orientation="h", y=1.15), font=dict(size=14),
                         yaxis_range=[0, max(3 * t * Ku, 1)])
        st.plotly_chart(f3, width="stretch")
    a1, a2 = st.columns(2)
    with a1: sticky("Keep borrowing until the <b>tax saving on one more rupee of debt</b> equals the <b>extra after-tax credit cost</b> it brings.", "yel", big=True)
    with a2: sticky("The extra credit cost has two parts: the higher spread on that new rupee, <b>plus</b> the higher spread now charged on all the existing debt. "
                    "That's the trade-off theory as one equation.", "pink")

# ------------------------------------------------------------------ tab 3
with tabs[5]:
    step = st.select_slider("Step", options=[5, 10], value=10, format_func=lambda x: f"{x}%")
    ws = np.round(np.arange(0, wmax + 1e-9, step / 100), 4)
    tb, _ = frame(p, ws)
    out = pd.DataFrame({
        "D/V": [f"{x:.0%}" for x in tb.w],
        "D/E": tb["D/E"].round(2),
        **({"Rating": [ladder_rating(x, p["ladder"]) for x in tb.w]} if model == "Rating ladder" else {}),
        "Equity beta": tb["Equity beta"].round(2),
        "Ke (%)": tb.Ke.round(2), "Kd pre-tax (%)": tb.Kd.round(2),
        "Kd after tax (%)": tb["Kd after tax"].round(2), "WACC (%)": tb.WACC.round(2)})
    best = int(tb.WACC.idxmin())
    st.dataframe(out.style.format(precision=2).apply(lambda r: ["background-color:#E6F4EC; font-weight:bold" if r.name == best else "" for _ in r], axis=1),
                 hide_index=True, width="stretch")
    st.download_button("Download table (CSV)", out.to_csv(index=False).encode(), "wacc_table.csv", "text/csv")
    rr = tb.iloc[best]
    st.markdown("<div class='pin-title'>📌 Check the best row by hand</div>", unsafe_allow_html=True)
    sticky("<br>".join(f"""
- D/E = (D/V) ÷ (E/V) = {rr.w:.2f} ÷ {1 - rr.w:.2f} = **{rr['D/E']:.3f}**
- βE = βA × [1 + (1 − t) × D/E] = {ba:.2f} × [1 + (1 − {t:.2f}) × {rr['D/E']:.3f}] = **{rr['Equity beta']:.3f}**
- Ke = Rf + βE × MRP = {rf:.2f}% + {rr['Equity beta']:.3f} × {mrp:.2f}% = **{rr.Ke:.2f}%**
- Kd × (1 − t) = {rr.Kd:.2f}% × (1 − {t:.2f}) = **{rr['Kd after tax']:.2f}%**
- WACC = (E/V) × Ke + (D/V) × Kd × (1 − t) = {1 - rr.w:.2f} × {rr.Ke:.2f}% + {rr.w:.2f} × {rr['Kd after tax']:.2f}% = **{rr.WACC:.2f}%**""".strip().split("\n")), "blue")

# ------------------------------------------------------------------ tab 4
with tabs[6]:
    sticky("🔁 How does the optimum move when <b>one</b> input changes? Everything else stays at the sidebar values.", "yel")
    which = st.radio("Vary", ["Tax rate", "Asset beta", "Spread steepness (b)"], horizontal=True)
    if which == "Spread steepness (b)" and model != "Smooth curve":
        sticky("Steepness applies to the smooth curve. Switch the spread model in the sidebar.", "blue")
    else:
        if which == "Tax rate":
            xs = np.arange(0, 0.451, 0.025); key = "t"; lab_x = "Tax rate (%)"; scale = 100
        elif which == "Asset beta":
            xs = np.arange(0.3, 2.01, 0.1); key = "ba"; lab_x = "Asset beta"; scale = 1
        else:
            xs = np.arange(5, 151, 5.0); key = "b"; lab_x = "Steepness b"; scale = 1
        res = []
        for x in xs:
            q = dict(p); q[key] = float(x)
            ws_, o_, ku_, _ = optimise(q, wmax)
            res.append((x * scale, ws_ * 100, o_["WACC"], ku_))
        rs = pd.DataFrame(res, columns=[lab_x, "Optimal D/V (%)", "Min WACC (%)", "Ku (%)"])
        f4 = go.Figure(go.Scatter(x=rs[lab_x], y=rs["Optimal D/V (%)"], mode="lines+markers", line=dict(color=NAVY, width=4)))
        f4.update_layout(height=420, xaxis_title=lab_x, yaxis_title="Optimal debt ratio (%)", template="simple_white", font=dict(size=15))
        st.plotly_chart(f4, width="stretch")
        msg = {"Tax rate": "Higher tax → a bigger shield → **more debt**. At 0% tax there's no tax benefit. Pure MM would say debt then doesn't matter at all; but in this model lenders also charge a spread that rises with debt, so with no tax any debt only adds cost and the optimum is **no debt**.",
               "Asset beta": "In this model a riskier business has a higher Ku, so each rupee of tax shield is worth more and the optimum creeps up. "
                             "In practice riskier businesses also face steeper spreads (change b too), which pulls the optimum down: "
                             "that's why volatile firms borrow less.",
               "Spread steepness (b)": "Steeper spreads (lenders more nervous: volatile cash flows, intangible assets) → **less debt**."}[which]
        sticky("💡 " + msg, "pink", big=True)
        st.dataframe(rs.round(2), hide_index=True, width="stretch")

# ------------------------------------------------------------------ tab 5
with tabs[7]:
    sticky("<b>The problem.</b> Choose the debt ratio D/V that makes WACC as small as possible.", "yel", big=True)
    st.latex(r"\text{WACC} = (\text{E/V}) \times \text{Ke} + (\text{D/V}) \times \text{Kd} \times (1 - t)")
    m1, m2 = st.columns(2)
    with m1: sticky("🟠 <b>Ke rises with debt</b> through the relevered beta.", "org")
    with m2: sticky("🔵 <b>Kd rises with debt</b> because the spread widens as the rating falls.", "blue")
    st.latex(r"\text{Ke} = \text{Rf} + \beta\text{E} \times \text{MRP}, \quad \beta\text{E} = \beta\text{A} \times [1 + (1 - t) \times \text{D/E}] \qquad \text{Kd} = \text{Rf} + \text{spread}")
    sticky("<b>Simplify.</b> Put Ke and Kd into WACC. (E/V) × D/E = D/V, so the E/V cancels. "
           "Write Ku = Rf + βA × MRP, the cost of capital with no debt:", "grn", big=True)
    st.latex(r"\text{WACC} = \text{Ku} \;-\; t \times \text{Ku} \times (\text{D/V}) \;+\; (1 - t) \times (\text{D/V}) \times \text{spread}")
    r1, r2, r3 = st.columns(3)
    with r1: sticky("<b>Ku</b><br>the no-debt cost of capital: the MM starting point.", "yel")
    with r2: sticky("<b>− t × Ku × (D/V)</b><br>the tax benefit: grows in a straight line with debt.", "grn")
    with r3: sticky("<b>+ (1 − t) × (D/V) × spread</b><br>the credit cost: grows faster and faster as the rating falls.", "pink")
    sticky("<b>Optimum.</b> Where the slope of WACC is zero: marginal tax saving = marginal after-tax credit cost.", "org", big=True)
    st.latex(r"t \times \text{Ku} = (1 - t) \times [\text{spread} + (\text{D/V}) \times \text{change in spread}]")
    o1, o2 = st.columns(2)
    with o1: sticky("With <b>t = 0</b> the left side is zero. In pure MM (no credit costs) debt then doesn't matter: WACC = Ku at every level. Here the spread still costs something, so debt only adds cost and the best is <b>no debt</b>.", "blue")
    with o2: sticky("⚠️ The model treats the rising spread as the only distress cost (no lost customers, suppliers or staff), "
                    "assumes a debt beta of zero when relevering, and is only as good as the spread curve. Read the answer as a range.", "pink")

# ------------------------------------------------------------------ tab 6
with tabs[9]:
    st.markdown("<div class='pin-title'>📌 Try these in class</div>", unsafe_allow_html=True)
    CQ = [("Set the tax rate to <b>0%</b>. Where is the optimum?", "No debt. With no tax there's no benefit from debt. Pure MM says debt is then irrelevant; add a credit spread that rises with debt and debt only adds cost."),
          ("Turn on <b>Hold the spread fixed</b>. What happens?", "WACC falls forever: Midland's debt dial."),
          ("Pick <b>Stable utility</b>, then <b>Volatile tech</b>. Who should borrow more, and why?", "The utility: lenders charge it less as it borrows."),
          ("On the <b>Rating ladder</b>, make BBB cheaper by 1 point. Does the optimum move?", "Often it jumps a whole band: step functions give lumpy answers."),
          ("How much WACC do you lose at <b>20%</b> debt instead of the optimum?", "Very little: the bottom is flat.")]
    cols_ = st.columns(2)
    for i, (q_, a_) in enumerate(CQ):
        with cols_[i % 2]:
            sticky(f"<b>{i + 1}.</b> {q_}<details style='margin-top:6px'><summary style='cursor:pointer'>show answer</summary>{a_}</details>",
                   ["yel", "pink", "grn", "blue", "org"][i])
    sticky("Raise debt step by step, let <b>Ke</b> and <b>Kd</b> both respond, and stop where <b>WACC stops falling</b>.", "org", big=True)

# ------------------------------------------------------------------ practice tab
with tabs[8]:
    practice_tab()

st.divider()
st.caption("Capital Structure · Dr. Shalini Velappan, IIM Tiruchirappalli · Illustrative teaching tool: spreads and "
           "ratings are assumptions, not market data.")
