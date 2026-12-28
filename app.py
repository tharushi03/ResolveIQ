"""SmartTriage demo app.

Run with:
    D:\\hf_cache\\venvs\\resolveiq\\Scripts\\python.exe -m streamlit run app.py

The app is deliberately thin: all of the modelling lives in ``src/`` so the
same code paths are used by the evaluation scripts and by the product.
"""
from __future__ import annotations

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.triage_service import DEFAULT_ABSTAIN_THRESHOLD, TriageService

st.set_page_config(page_title="SmartTriage", page_icon="🎫", layout="wide")

st.title("🎫 SmartTriage")
st.caption(
    "Automatic ticket triage: category, priority, routing queue and a suggested "
    "reply, with an abstention path to a human when the model is not confident."
)

with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Abstention threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(DEFAULT_ABSTAIN_THRESHOLD),
        step=0.05,
        help="Predictions below this confidence are sent to a human instead of auto-routed.",
    )
    use_calibrated = st.checkbox(
        "Use the calibrated per-language threshold",
        value=True,
        help=(
            "The threshold is picked from the coverage/accuracy curve on held-out "
            "data, separately for each language. Uncheck to use the slider above."
        ),
    )
    st.markdown(
        """
**Model card**
- Priority & routing: TF-IDF (1-2 grams) + logistic regression, one model per language
- Second opinion on IT topics: model trained on the synthetic IT-ticket dataset
- Answer suggestion: TF-IDF retrieval over past resolved tickets
- Trained on `Tobi-Bueck/customer-support-tickets` (CC BY-NC 4.0)
        """
    )


@st.cache_resource
def get_service(threshold: float, calibrated: bool) -> TriageService:
    return TriageService(quick=True, calibrate=calibrated, abstain_threshold=threshold)


st.info("Loading models, this takes a few seconds the first time...")
service = get_service(threshold, use_calibrated)

with st.sidebar:
    if use_calibrated:
        st.markdown("**Calibrated thresholds**")
        for language, value in service.thresholds.items():
            st.markdown(f"- `{language}`: **{value:.2f}**")

tab_triage, tab_batch, tab_about = st.tabs(["Triage a ticket", "Batch triage", "How it works"])

with tab_triage:
    subject = st.text_input("Subject", placeholder="VPN not working for the whole office")
    body = st.text_area(
        "Body",
        height=180,
        placeholder="Since this morning nobody in the finance team can reach the intranet...",
    )

    if st.button("Triage", type="primary"):
        if not (subject.strip() or body.strip()):
            st.warning("Enter a subject or a body first.")
        else:
            result = service.triage(subject, body)
            left, right = st.columns([1, 1])

            with left:
                st.subheader("Prediction")
                if result.priority:
                    st.metric("Priority", result.priority.label,
                              f"{result.priority.confidence:.0%} confidence")
                if result.queue:
                    st.metric("Routing queue", result.queue.label,
                              f"{result.queue.confidence:.0%} confidence")
                if result.category:
                    st.metric("IT topic (synthetic model)", result.category.label,
                              f"{result.category.confidence:.0%} confidence")
                st.write(f"**Detected language:** {result.language}")

            with right:
                st.subheader("Decision")
                if result.needs_human:
                    st.error("🔁 Handed to a human")
                else:
                    st.success("✅ Auto-routed")
                st.write(result.reason)
                applied = (
                    service.thresholds.get(result.language, threshold)
                    if use_calibrated else threshold
                )
                st.caption(
                    f"Threshold in use for `{result.language}`: {applied:.2f}"
                    + (" (calibrated)" if use_calibrated else " (manual)")
                )
                st.caption(
                    "Confidence is measured as excess over chance, so the priority "
                    "and queue models are compared on the same scale."
                )

                if result.priority and result.priority.alternatives:
                    st.write("**Other candidate priorities**")
                    st.dataframe(
                        pd.DataFrame(
                            result.priority.alternatives,
                            columns=["priority", "probability"],
                        ),
                        hide_index=True,
                    )

            st.subheader("Suggested reply (retrieved from a past ticket)")
            if result.suggested_answer:
                st.caption(f"Closest past ticket: {result.suggested_ticket}")
                st.info(result.suggested_answer)
            else:
                st.caption("No similar past ticket found.")

with tab_batch:
    st.write("Paste one ticket per line (subject | body). Every line is triaged.")
    pasted = st.text_area(
        "Tickets",
        height=200,
        value=(
            "Printer on floor 2 is offline | The printer on floor 2 shows a red light and will not print anything"
            "\nVPN down | Nobody in the sales team can reach the VPN since 9am, this is urgent"
            "\nInvoice question | I was charged twice for invoice 88213 and need a refund"
        ),
    )
    if st.button("Triage all"):
        lines = [line for line in pasted.splitlines() if line.strip()]
        if not lines:
            st.warning("Paste at least one ticket.")
        else:
            rows = []
            for line in lines:
                parts = line.split("|", 1)
                subject = parts[0].strip()
                body = parts[1].strip() if len(parts) > 1 else ""
                outcome = service.triage(subject, body, suggest_answer=False)
                rows.append(
                    {
                        "subject": subject,
                        "language": outcome.language,
                        "priority": outcome.priority.label if outcome.priority else None,
                        "priority_conf": (
                            round(outcome.priority.confidence, 3) if outcome.priority else None
                        ),
                        "queue": outcome.queue.label if outcome.queue else None,
                        "needs_human": outcome.needs_human,
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with tab_about:
    st.markdown(
        """
### What this does
A support inbox receives a ticket. SmartTriage returns:

1. **Priority** (low → critical)
2. **Routing queue** (which team should pick it up)
3. **An IT topic** from a model trained on the synthetic IT-ticket dataset
4. **A suggested reply**, retrieved from the closest past resolved ticket
5. **An abstention decision** — if the model is not confident enough, the
   ticket is handed to a human instead of being mis-routed

### Why the abstention step matters
The priority model is right about half the time on hard tickets, and it is
over-confident about that. Raising the threshold trades coverage for
accuracy: fewer tickets are auto-routed, but the ones that are, are more
often right. The trade-off curve is in `artifacts/results.json`.

### Data
- `Tobi-Bueck/customer-support-tickets` — real bilingual support tickets, CC BY-NC 4.0
- `shreyabatra6/it-ticket-triage` — synthetic IT tickets, Apache-2.0

### Known limits
- The routing label space differs by language (10 queues in English, 52 in German),
  so the two models are kept separate on purpose.
- The synthetic IT model has a different label space from the queue model and is
  shown as a hint, not as a routing decision.
- The answer suggestion retrieves a real past answer, but it may not be the right
  answer for a new ticket. It is a starting point for a human, not an auto-send.
        """
    )
