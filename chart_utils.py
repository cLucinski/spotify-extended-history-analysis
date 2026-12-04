# chart_utils.py
"""Helpers for showing Plotly charts with the selected date range in the title."""
import streamlit as st


def format_date_range(start, end):
    """e.g. 'March 2, 2024 – May 31, 2026' (avoids %-d, which breaks on Windows)."""
    fmt = lambda d: f"{d.day:02d} {d:%B} {d.year}"
    return f"{fmt(start)} – {fmt(end)}"


def show_chart(fig, subtitle=None, **kwargs):
    """Drop-in replacement for st.plotly_chart.

    Adds the date range as a smaller second line under the chart's existing
    title. The text comes from st.session_state['date_range_text'] unless
    `subtitle` is given. If the title already contains it, nothing is added.
    Extra keyword arguments (e.g. key=...) go straight to st.plotly_chart.
    """
    subtitle = subtitle or st.session_state.get("date_range_text")
    if subtitle:
        base = fig.layout.title.text or ""
        if subtitle not in base:
            text = f"{base}<br><sup>{subtitle}</sup>" if base else f"<sup>{subtitle}</sup>"
            # Keep at least Plotly's default top margin so two lines fit.
            fig.update_layout(title_text=text, margin_t=max(fig.layout.margin.t or 0, 100))
    return st.plotly_chart(fig, **kwargs)
