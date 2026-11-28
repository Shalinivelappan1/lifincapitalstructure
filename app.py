"""
Capital Structure Optimiser
Find the debt ratio that minimises WACC.

WACC(w) = Ku − t·Ku·w + (1 − t)·w·s(w)
Optimum: t·Ku = (1 − t)·[s(w) + w·s'(w)]
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import brentq

NAVY, ORG, GRN, RED, GREY = "#213F9A", "#B05C1A", "#1E7A45", "#B23A48", "#5B6075"

st.set_page_config(page_title="Capital Structure Optimiser", page_icon="⚖️", layout="wide")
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
    st.sidebar.latex(r"s(w) = a + b\,w^{n}")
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
st.title("Capital Structure Optimiser")
st.markdown("Raise debt step by step, let **Ke** and **Kd** both respond, and find where **WACC stops falling**.")

c = st.columns(5)
c[0].metric("Optimal debt ratio (D/V)", f"{w_star:.1%}")
c[1].metric("Minimum WACC", f"{opt['WACC']:.2f}%", f"{opt['WACC'] - Ku:+.2f} pts vs no debt", delta_color="inverse")
c[2].metric("WACC with no debt (Ku)", f"{Ku:.2f}%")
c[3].metric("Ke at optimum", f"{opt['Ke']:.2f}%", f"equity beta {opt['Equity beta']:.2f}", delta_color="off")
lab = ladder_rating(w_star, p["ladder"]) if model == "Rating ladder" else f"spread {opt['Spread']:.2f}%"
c[4].metric("Kd at optimum (pre-tax)", f"{opt['Kd']:.2f}%", lab, delta_color="off")

if p["fixed_spread"]:
    st.markdown(f"<div class='big-note'>With the spread held fixed, WACC falls all the way to the edge of the search "
                f"({wmax:.0%} debt). This is Midland's debt dial: it counts the tax shield but not the rising cost of "
                f"distress, so it says <b>borrow forever</b>. Switch the toggle off to see the optimum appear.</div>",
                unsafe_allow_html=True)
elif w_star >= wmax - 1e-3:
    st.markdown("<div class='big-note'>The optimum is at the edge of the search range: the tax benefit still beats the "
                "credit cost. Make the spread steeper or widen the search range.</div>", unsafe_allow_html=True)
else:
    near = df[df["WACC"] <= opt["WACC"] + 0.10]
    st.markdown(f"<div class='ok-note'>Lowest WACC at <b>{w_star:.1%}</b> debt ({opt['WACC']:.2f}%), found by {method}. "
                f"The bottom is flat: anywhere from <b>{near['w'].min():.0%} to {near['w'].max():.0%}</b> is within 0.1 point, "
                f"so set a target <b>range</b>, not a point.</div>", unsafe_allow_html=True)

tabs = st.tabs(["📉 Find the minimum", "⚖️ Why: the trade-off", "📋 Table", "🔁 Sensitivity", "📐 The maths", "🎓 Classroom"])

# ------------------------------------------------------------------ tab 1
with tabs[0]:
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
    st.caption("Ke rises because debt makes the owners' share riskier (relevered beta). Kd rises because the rating falls. "
               "WACC first falls (the tax shield wins), then rises (credit costs win).")

# ------------------------------------------------------------------ tab 2
with tabs[1]:
    l, r = st.columns(2)
    with l:
        st.subheader("Benefit vs cost, in WACC points")
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=df.w * 100, y=df["Tax benefit"], name="Tax benefit  t·Ku·w", line=dict(color=GRN, width=4)))
        f2.add_trace(go.Scatter(x=df.w * 100, y=df["Credit cost"], name="Credit cost  (1−t)·w·s(w)", line=dict(color=RED, width=4)))
        f2.add_trace(go.Scatter(x=df.w * 100, y=df["Tax benefit"] - df["Credit cost"], name="Net saving = Ku − WACC",
                                line=dict(color=NAVY, width=4, dash="dash")))
        f2.add_vline(x=w_star * 100, line_color=GRN, line_dash="dot")
        f2.update_layout(height=430, xaxis_title="Debt ratio (%)", yaxis_title="WACC points", template="simple_white",
                         legend=dict(orientation="h", y=1.15), font=dict(size=14))
        st.plotly_chart(f2, width="stretch")
    with r:
        st.subheader("Marginal benefit = marginal cost")
        g = df.w.to_numpy()
        mb = np.full_like(g, t * Ku)
        mc = np.gradient(df["Credit cost"].to_numpy(), g)
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=g * 100, y=mb, name="Marginal tax benefit  t·Ku", line=dict(color=GRN, width=4)))
        f3.add_trace(go.Scatter(x=g * 100, y=mc, name="Marginal credit cost", line=dict(color=RED, width=4)))
        f3.add_vline(x=w_star * 100, line_color=GRN, line_dash="dot",
                     annotation_text=f"optimum {w_star:.0%}", annotation_position="top")
        f3.update_layout(height=430, xaxis_title="Debt ratio (%)", yaxis_title="% per unit of D/V", template="simple_white",
                         legend=dict(orientation="h", y=1.15), font=dict(size=14),
                         yaxis_range=[0, max(3 * t * Ku, 1)])
        st.plotly_chart(f3, width="stretch")
    st.markdown("**Keep borrowing until the tax saving on one more rupee of debt equals the extra after-tax credit cost it brings** "
                "(the higher spread on that rupee, plus the higher spread now charged on all existing debt). "
                "That's the trade-off theory as a first-order condition.")

# ------------------------------------------------------------------ tab 3
with tabs[2]:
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
    st.dataframe(out.style.apply(lambda r: ["background-color:#E6F4EC; font-weight:bold" if r.name == best else "" for _ in r], axis=1),
                 hide_index=True, width="stretch")
    st.download_button("Download table (CSV)", out.to_csv(index=False).encode(), "wacc_table.csv", "text/csv")
    with st.expander("Check one row by hand"):
        rr = tb.iloc[best]
        st.markdown(f"""
- D/E = {rr.w:.2f} ÷ {1 - rr.w:.2f} = **{rr['D/E']:.3f}**
- Equity beta = {ba:.2f} × [1 + (1 − {t:.2f}) × {rr['D/E']:.3f}] = **{rr['Equity beta']:.3f}**
- Ke = {rf:.2f}% + {rr['Equity beta']:.3f} × {mrp:.2f}% = **{rr.Ke:.2f}%**
- Kd after tax = {rr.Kd:.2f}% × (1 − {t:.2f}) = **{rr['Kd after tax']:.2f}%**
- WACC = {1 - rr.w:.2f} × {rr.Ke:.2f}% + {rr.w:.2f} × {rr['Kd after tax']:.2f}% = **{rr.WACC:.2f}%**""")

# ------------------------------------------------------------------ tab 4
with tabs[3]:
    st.markdown("How does the optimum move when one input changes? Everything else stays at the sidebar values.")
    which = st.radio("Vary", ["Tax rate", "Asset beta", "Spread steepness (b)"], horizontal=True)
    if which == "Spread steepness (b)" and model != "Smooth curve":
        st.info("Steepness applies to the smooth curve. Switch the spread model in the sidebar.")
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
        msg = {"Tax rate": "Higher tax → a bigger shield → **more debt**. At 0% tax there's no benefit, so the optimum is no debt (MM).",
               "Asset beta": "In this model a riskier business has a higher Ku, so each rupee of tax shield is worth more and the optimum creeps up. "
                             "In practice riskier businesses also face steeper spreads (change b too), which pulls the optimum down: "
                             "that's why volatile firms borrow less.",
               "Spread steepness (b)": "Steeper spreads (lenders more nervous: volatile cash flows, intangible assets) → **less debt**."}[which]
        st.markdown(msg)
        st.dataframe(rs.round(2), hide_index=True, width="stretch")

# ------------------------------------------------------------------ tab 5
with tabs[4]:
    st.markdown("**The problem.** Choose the debt ratio w = D/V to minimise")
    st.latex(r"\text{WACC}(w) = (1-w)\,K_e(w) + w\,K_d(w)\,(1-t)")
    st.markdown("with the two links")
    st.latex(r"K_e(w) = R_f + \beta_A\Big[1 + (1-t)\tfrac{w}{1-w}\Big]\,\text{MRP} \qquad K_d(w) = R_f + s(w)")
    st.markdown("**Simplify.** Substituting, the (1 − w) cancels. With Ku = Rf + βA × MRP:")
    st.latex(r"\text{WACC}(w) = K_u \;-\; t\,K_u\,w \;+\; (1-t)\,w\,s(w)")
    st.markdown("- **Ku**: the no-debt cost of capital (MM).\n- **− t·Ku·w**: the tax benefit, straight-line in debt.\n"
                "- **+ (1 − t)·w·s(w)**: the credit cost, rising faster and faster as the rating falls.")
    st.markdown("**Optimum.** Set the derivative to zero:")
    st.latex(r"t\,K_u = (1-t)\,\big[s(w) + w\,s'(w)\big]")
    st.markdown("Marginal tax saving = marginal after-tax credit cost. With t = 0 the left side is zero: no optimum, MM holds.")
    st.markdown("**Limits of the model.** It treats the rising spread as the only cost of distress (it leaves out lost customers, "
                "suppliers and staff), assumes a debt beta of zero when relevering, and is only as good as the spread curve. "
                "Read the answer as a range.")

# ------------------------------------------------------------------ tab 6
with tabs[5]:
    st.markdown("""
**Try these in class**
1. Set the tax rate to **0%**. Where is the optimum? *(No debt: MM without taxes. Debt only adds cost.)*
2. Turn on **Hold the spread fixed**. What happens? *(WACC falls forever: Midland's debt dial.)*
3. Pick **Stable utility**, then **Volatile tech**. Who should borrow more, and why? *(The utility: lenders charge it less as it borrows.)*
4. On the **Rating ladder**, make BBB cheaper by 1 point. Does the optimum move? *(Often it jumps a whole band: step functions give lumpy answers.)*
5. How much WACC do you lose at **20%** debt instead of the optimum? *(Very little: the bottom is flat.)*

**The one line to remember:** *Raise debt step by step, let Ke and Kd both respond, and stop where WACC stops falling.*
""")

st.divider()
st.caption("Capital Structure Optimiser · Dr. Shalini Velappan, IIM Tiruchirappalli · Illustrative teaching tool: spreads and "
           "ratings are assumptions, not market data.")
