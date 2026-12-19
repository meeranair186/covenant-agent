"""Streamlit dashboard for the Covenant Monitoring Agent.

    streamlit run dashboard/app.py

Flow: pick sample data or upload an agreement PDF + loan tape -> review the
extracted covenants (editable) -> borrowing base, covenant results, summary.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from covenant_monitor.config import get_settings  # noqa: E402
from covenant_monitor.extraction.pdf_reader import load_agreement  # noqa: E402
from covenant_monitor.extraction.rule_extractor import extract_rule_based  # noqa: E402
from covenant_monitor.models import CheckStatus, Covenant, CovenantType  # noqa: E402
from covenant_monitor.pipeline.borrowing_base import (  # noqa: E402
    CONCENTRATION_DIMENSIONS,
    concentration_table,
)
from covenant_monitor.service import monitor  # noqa: E402

SAMPLES = ROOT / "data" / "samples"
SERIES = "#257de0"
NEUTRAL = "#9c9c9c"
STATUS_COLOR = {"breach": "#dc3c3d", "near_miss": "#fbb315", "pass": "#0aac23", "not_evaluated": NEUTRAL}
STATUS_LABEL = {"breach": "🔴 Breach", "near_miss": "🟠 Near miss", "pass": "🟢 Pass", "not_evaluated": "⚪ N/A"}

st.set_page_config(page_title="Covenant Monitor", page_icon="📑", layout="wide")
settings = get_settings()


@st.cache_data(show_spinner=False)
def extract_cached(pdf_bytes: bytes, method: str) -> tuple[list[dict], list[dict]]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "agreement.pdf"
        path.write_bytes(pdf_bytes)
        agreement = load_agreement(path)
    if method == "llm":
        from covenant_monitor.extraction.agent import extract_with_llm

        res = extract_with_llm(agreement)
        return [c.model_dump(mode="json") for c in res.covenants], res.trace
    return [c.model_dump(mode="json") for c in extract_rule_based(agreement)], []


def usd(v: float | None) -> str:
    if v is None:
        return "—"
    return f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}"


# ----------------------------------------------------------------- sidebar
st.sidebar.title("📑 Covenant Monitor")
source = st.sidebar.radio("Data", ["Sample facility", "Upload my own"])
manifest = json.loads((SAMPLES / "manifest.json").read_text()) if (SAMPLES / "manifest.json").exists() else None

pdf_bytes = tape_source = None
outstanding = 0.0
as_of = date.today()
methods = ["Regex baseline"] + (["LLM agent"] if settings.llm_available else [])

if source == "Sample facility":
    if not manifest:
        st.error("Sample data missing. Run `python scripts/generate_data.py` first.")
        st.stop()
    scenario = st.sidebar.selectbox("Month / scenario", list(manifest["tapes"]), index=1)
    t = manifest["tapes"][scenario]
    pdf_bytes = (SAMPLES / manifest["agreement"]).read_bytes()
    tape_source = SAMPLES / t["file"]
    outstanding = st.sidebar.number_input("Advances outstanding ($)", value=float(t["facility_outstanding"]),
                                          step=1_000_000.0, format="%.0f")
    as_of = date.fromisoformat(manifest["as_of"])
    methods.append("Analyst-reviewed (ground truth)")
else:
    up_pdf = st.sidebar.file_uploader("Credit agreement (PDF)", type=["pdf"])
    up_tape = st.sidebar.file_uploader("Loan tape (CSV)", type=["csv"])
    outstanding = st.sidebar.number_input("Advances outstanding ($)", value=0.0, step=1_000_000.0, format="%.0f")
    as_of = st.sidebar.date_input("As of", value=date.today())
    if up_pdf:
        pdf_bytes = up_pdf.getvalue()
    if up_tape:
        tape_source = pd.read_csv(up_tape, dtype=str, keep_default_na=False)

default_method = "LLM agent" if "LLM agent" in methods else methods[-1]
method = st.sidebar.radio("Covenant extraction", methods, index=methods.index(default_method))
if not settings.llm_available:
    st.sidebar.caption("Set `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY`) to enable the LLM agent.")

if pdf_bytes is None or tape_source is None:
    st.title("Covenant Monitoring Agent")
    st.info("Upload a credit agreement PDF and a monthly loan tape, or switch to the sample facility.")
    st.stop()

# ------------------------------------------------------------- covenants
trace: list[dict] = []
if method == "Analyst-reviewed (ground truth)":
    labels = json.loads((SAMPLES / "sample_agreement.labels.json").read_text())["covenants"]
    cov_dicts = [Covenant.make(CovenantType(c["type"]), c["threshold"], clause_ref=c["clause_ref"],
                               extracted_by="human").model_dump(mode="json") for c in labels]
else:
    with st.spinner("Reading the agreement…"):
        cov_dicts, trace = extract_cached(pdf_bytes, "llm" if method == "LLM agent" else "rule")

st.title("Covenant Monitoring Agent")
st.caption(f"As of {as_of:%d %b %Y} · extraction: {method}")

with st.expander("① Extracted covenants — review and edit before testing", expanded=True):
    st.caption("Percentages are fractions (0.85 = 85%). Edit a threshold or add a missing row; "
               "results below update immediately.")
    edit_df = pd.DataFrame(cov_dicts)[["type", "threshold", "clause_ref", "clause_text", "extracted_by"]] \
        if cov_dicts else pd.DataFrame(columns=["type", "threshold", "clause_ref", "clause_text", "extracted_by"])
    edited = st.data_editor(
        edit_df, num_rows="dynamic", width="stretch", hide_index=True,
        column_config={
            "type": st.column_config.SelectboxColumn(options=[t.value for t in CovenantType], required=True),
            "threshold": st.column_config.NumberColumn(format="%.4g", required=True),
            "clause_text": st.column_config.TextColumn(width="large"),
        },
    )
    missing = [t.value for t in (CovenantType.ADVANCE_RATE,) if t.value not in set(edited["type"])]
    if missing:
        st.warning(f"No **{', '.join(missing)}** found — the borrowing base will be zero. "
                   "Add it above (this is what the regex baseline misses on hard drafting).")
    if trace:
        st.caption(f"Agent used {len(trace)} tool calls.")
        st.dataframe(pd.DataFrame(trace)[["step", "tool", "args", "result"]], width="stretch",
                     hide_index=True)

covenants = []
for row in edited.dropna(subset=["type", "threshold"]).to_dict("records"):
    covenants.append(Covenant.make(CovenantType(row["type"]), float(row["threshold"]),
                                   clause_ref=str(row.get("clause_ref") or ""),
                                   clause_text=str(row.get("clause_text") or ""),
                                   extracted_by=row.get("extracted_by") or "human"))

facility_name = "Sample facility" if source == "Sample facility" else "Uploaded facility"
run, loans = monitor(covenants, tape_source, outstanding, as_of, facility_name, llm_summary=False)
bb = run.borrowing_base
counts = {s: sum(c.status == s for c in run.checks) for s in CheckStatus}

# ------------------------------------------------------------------ KPIs
k = st.columns(5)
k[0].metric("Borrowing base", usd(bb.borrowing_base))
k[1].metric("Outstanding", usd(bb.facility_outstanding))
k[2].metric("Availability", usd(bb.availability),
            delta="deficiency" if bb.availability < 0 else None, delta_color="inverse")
k[3].metric("🔴 Breaches", counts[CheckStatus.BREACH])
k[4].metric("🟠 Near misses", counts[CheckStatus.NEAR_MISS])

left, right = st.columns([1.1, 1])
with left:
    st.subheader("② Borrowing base")
    steps = [("Total pool", bb.total_pool_balance, "absolute"),
             ("Ineligible", -bb.ineligible_balance, "relative"),
             ("Excess concentration", -bb.excess_concentration, "relative"),
             ("Adjusted eligible", bb.adjusted_eligible_balance, "total"),
             (f"Advance-rate haircut ({1 - bb.advance_rate:.1%})", -(bb.adjusted_eligible_balance - bb.borrowing_base), "relative"),
             ("Borrowing base", bb.borrowing_base, "total")]
    fig = go.Figure(go.Waterfall(
        x=[s[0] for s in steps], y=[s[1] for s in steps], measure=[s[2] for s in steps],
        text=[usd(abs(s[1])) for s in steps], textposition="outside",
        increasing={"marker": {"color": SERIES}}, decreasing={"marker": {"color": NEUTRAL}},
        totals={"marker": {"color": SERIES}}, connector={"line": {"width": 1, "color": "#cccccc"}},
        hovertemplate="%{x}: %{text}<extra></extra>",
    ))
    fig.add_hline(y=bb.facility_outstanding, line_dash="dash", line_color=STATUS_COLOR["breach"] if bb.availability < 0 else "#666666",
                  )
    fig.update_layout(height=380, margin=dict(t=20, b=10, l=10, r=10), showlegend=False,
                      yaxis=dict(gridcolor="rgba(128,128,128,0.15)", tickprefix="$"))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Dashed line = advances outstanding ({usd(bb.facility_outstanding)}).")
    if bb.ineligible_by_reason:
        st.caption("Ineligible balance by first failing criterion")
        st.dataframe(pd.DataFrame({"reason": list(bb.ineligible_by_reason),
                                   "balance": [usd(v) for v in bb.ineligible_by_reason.values()]}),
                     hide_index=True, width="stretch")

with right:
    st.subheader("③ Covenant results")
    rows = []
    for c in sorted(run.checks, key=lambda c: ["breach", "near_miss", "pass", "not_evaluated"].index(c.status.value)):
        cov = c.covenant
        is_elig = cov.type.value.startswith("eligibility")
        fmt = (lambda v: usd(v)) if (cov.unit == "usd" or is_elig) else (
            (lambda v: f"{v:.2%}") if cov.unit == "pct" else (lambda v: f"{v:g}"))
        limit = f"{'≤' if cov.direction == 'max' else '≥'} " + (
            f"{cov.threshold:.2%}" if cov.unit == "pct" else usd(cov.threshold) if cov.unit == "usd" else f"{cov.threshold:g}")
        rows.append({"Status": STATUS_LABEL[c.status.value], "Covenant": cov.type.value, "Limit": limit,
                     "Actual": fmt(c.actual) if c.actual is not None else "—", "Clause": cov.clause_ref,
                     "Detail": c.detail})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=420)

# ---------------------------------------------------------- concentrations
conc = [c for c in covenants if c.type in CONCENTRATION_DIMENSIONS]
if conc:
    st.subheader("④ Concentrations (share of eligible pool)")
    cols = st.columns(len(conc))
    eligible = loans[loans["eligible"]]
    for col, cov in zip(cols, conc, strict=False):
        dim = CONCENTRATION_DIMENSIONS[cov.type]
        table = concentration_table(eligible, dim).head(10)
        if dim == "obligor_id":
            names = eligible.drop_duplicates("obligor_id").set_index("obligor_id")["obligor_name"]
            labels_ = [str(names.get(i, i)) for i in table.index]
        else:
            labels_ = [str(i) for i in table.index]
        colors = [STATUS_COLOR["breach"] if s > cov.threshold else STATUS_COLOR["near_miss"]
                  if s >= cov.threshold * (1 - settings.near_miss_buffer) else SERIES for s in table["share"]]
        f = go.Figure(go.Bar(x=table["share"][::-1], y=labels_[::-1], orientation="h",
                             marker={"color": colors[::-1], "cornerradius": 4},
                             customdata=[usd(v) for v in table["balance"][::-1]],
                             hovertemplate="%{y}: %{x:.2%} (%{customdata})<extra></extra>"))
        f.add_vline(x=cov.threshold, line_dash="dash", line_color="#666666",
                    annotation_text=f"limit {cov.threshold:.0%}", annotation_position="top")
        f.update_layout(title=dim.replace("_id", "").title(), height=340, margin=dict(t=40, b=10, l=10, r=10),
                        xaxis=dict(tickformat=".0%", gridcolor="rgba(128,128,128,0.15)"))
        col.plotly_chart(f, width="stretch")
    st.caption("Blue = within limit · amber = near miss · red = over limit (excess deducted from the borrowing base).")

# --------------------------------------------------------------- summary
st.subheader("⑤ One-page summary")
st.markdown(run.summary_markdown)
d1, d2 = st.columns(2)
d1.download_button("Download summary (.md)", run.summary_markdown, file_name="covenant_summary.md")
d2.download_button("Download full run (.json)", run.model_dump_json(indent=2), file_name="covenant_run.json")

with st.expander("Data quality report"):
    st.json(run.data_quality)
with st.expander("Loan-level eligibility"):
    st.dataframe(loans[["loan_id", "obligor_name", "state", "industry", "outstanding_balance", "days_past_due",
                        "fico", "remaining_term_months", "eligible", "ineligible_reason"]],
                 hide_index=True, width="stretch")
