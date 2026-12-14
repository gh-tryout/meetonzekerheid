"""Streamlit interface for a GUM measurement-uncertainty calculation."""

from __future__ import annotations

import hashlib
import html
import json
import math
import re

import altair as alt
import pandas as pd
import streamlit as st
import sympy

from formula_field import formula_input
from engine import (
    DISTRIBUTIONS,
    Budget,
    FormulaError,
    MonteCarloResult,
    ParsedModel,
    QuantityInput,
    build_correlation_matrix,
    evaluate,
    monte_carlo,
    numeric_column,
    parse_model,
    parse_number_series,
    range_points,
    read_measurement_table,
    richest_column,
    summarize_direct_stdev,
    summarize_type_a,
    sweep,
    uncertainty_function_latex,
)

COLUMNS = [
    "variabele",
    "omschrijving",
    "waarde",
    "eenheid",
    "type",
    "verdeling",
    "onzekerheid",
    "k",
    "vrijheidsgraden",
    "opmerking",
]

_NAME = re.compile(r"[^\w\- ]+", re.UNICODE)

EXAMPLE_INPUTS = {
    "U": {
        "omschrijving": "spanning",
        "waarde": "10",
        "eenheid": "V",
        "type": "B",
        "verdeling": "Normaal",
        "onzekerheid": "0,1",
        "k": "2",
        "vrijheidsgraden": "∞",
        "opmerking": "spanning",
    },
    "I": {
        "omschrijving": "stroom",
        "waarde": "2",
        "eenheid": "A",
        "type": "B",
        "verdeling": "Normaal",
        "onzekerheid": "0,5%",
        "k": "2",
        "vrijheidsgraden": "∞",
        "opmerking": "stroom, 0,5 procent van de waarde",
    },
}

SAMPLE_CSV = "meting\n1,98\n2,01\n1,99\n2,02\n2,00\n1,97\n2,03\n"

# Omschrijving and opmerking are each about 20% of the row: 3.08 / 15.41.
QUANTITY_WIDTHS = [1.05, 3.08, 1.35, 0.85, 1.1, 1.2, 1.7, 0.65, 1.35, 3.08]
QUANTITY_HEADERS = [
    "Variabele",
    "Omschrijving",
    "Waarde",
    "Eenheid",
    "Type",
    "Verdeling",
    "Onzekerheid of halfbreedte",
    "k",
    "Vrijheidsgraden",
    "Opmerking",
]
MAX_POINTS = 4


def value_column(point: int) -> str:
    return "waarde" if point == 1 else f"waarde_{point}"


def uncertainty_column(point: int) -> str:
    return "onzekerheid" if point == 1 else f"onzekerheid_{point}"


def point_field_names() -> list[str]:
    names = [column for column in COLUMNS if column != "variabele"]
    for point in range(2, MAX_POINTS + 1):
        names.extend((value_column(point), uncertainty_column(point)))
    return names


def point_count() -> int:
    raw = st.session_state.get("aantal_meetpunten", 1)
    try:
        count = int(raw)
    except (TypeError, ValueError):
        count = 1
    return min(MAX_POINTS, max(1, count))


def series_key(name: str, point: int) -> str:
    return f"series_{name}" if point == 1 else f"series_{name}_{point}"


def pooled_key(name: str, point: int) -> str:
    return f"pooled_{name}" if point == 1 else f"pooled_{name}_{point}"


def pooled_dof_key(name: str, point: int) -> str:
    return f"pooled_dof_{name}" if point == 1 else f"pooled_dof_{name}_{point}"


def stdev_key(name: str, point: int) -> str:
    return f"stdev_{name}" if point == 1 else f"stdev_{name}_{point}"


def count_key(name: str, point: int) -> str:
    return f"count_{name}" if point == 1 else f"count_{name}_{point}"


def point_bucket(stored: dict, point: int, create: bool = False) -> dict:
    if point == 1:
        return stored
    if create:
        return stored.setdefault("extra", {}).setdefault(str(point), {})
    return (stored.get("extra") or {}).get(str(point), {})


def quantity_layout(count: int) -> tuple[list[float], list[str], list[tuple[str, str, str]]]:
    """Column widths, headers and fields. One value and one uncertainty per meetpunt."""
    description = 3.08 if count == 1 else 2.2
    value_width = 1.35
    uncertainty_width = 1.7 if count == 1 else 1.35
    comment = 3.08 if count == 1 else 2.2
    headers = ["Variabele", "Omschrijving"]
    widths = [1.05, description]
    fields: list[tuple[str, str, str]] = [("omschrijving", "Omschrijving", "area")]
    for point in range(1, count + 1):
        label = "Waarde" if count == 1 else f"Waarde {point}"
        headers.append(label)
        widths.append(value_width)
        fields.append((value_column(point), label, "text"))
    headers.extend(["Eenheid", "Type", "Verdeling"])
    widths.extend([0.85, 1.1, 1.2])
    fields.extend(
        [
            ("eenheid", "Eenheid", "text"),
            ("type", "Type", "type"),
            ("verdeling", "Verdeling", "distribution"),
        ]
    )
    for point in range(1, count + 1):
        label = "Onzekerheid of halfbreedte" if count == 1 else f"Onzekerheid {point}"
        headers.append(label)
        widths.append(uncertainty_width)
        fields.append((uncertainty_column(point), label, "text"))
    headers.extend(["k", "Vrijheidsgraden", "Opmerking"])
    widths.extend([0.65, 1.35, comment])
    fields.extend(
        [
            ("k", "k", "text"),
            ("vrijheidsgraden", "Vrijheidsgraden", "text"),
            ("opmerking", "Opmerking", "area"),
        ]
    )
    return widths, headers, fields


def main() -> None:
    st.set_page_config(page_title="Meetonzekerheid", layout="wide")
    init_state()
    st.title("Meetonzekerheid")
    st.write(
        "Voer een meetmodel in. Elke grootheid uit de formule krijgt een regel "
        "voor de waarde, het type, de verdeling en de onzekerheid. "
        "De gecombineerde standaardonzekerheid wordt berekend met de eerstegraads GUM-methode. "
        "Daarnaast kan dezelfde invoer met Monte Carlo worden doorgerekend. "
        "Correlaties tussen grootheden kunnen worden ingevoerd en tellen in beide berekeningen mee."
    )
    render_storage()
    render_model()
    model = current_model()
    if model is None:
        render_word_button(None, [], None, "")
        return
    rows = render_quantity_table(model)
    render_type_a(rows)
    correlations, correlation_error = render_correlations(model)
    budget, error = render_budget(model, rows, correlations, correlation_error)
    monte_carlo_result = render_monte_carlo(model, rows, budget, correlations)
    render_word_button(model, rows, budget, error, monte_carlo_result)
    render_sweep(model, rows, correlations, correlation_error)


def init_state() -> None:
    st.session_state.setdefault("formule", "P = U*I")
    st.session_state.setdefault("inputs", {name: dict(values) for name, values in EXAMPLE_INPUTS.items()})
    st.session_state.setdefault("formula_generation", 0)
    st.session_state.setdefault("measurements", {})
    st.session_state.setdefault("csv_generation", {})
    st.session_state.setdefault("result_unit", "W")
    st.session_state.setdefault("confidence", 0.95)
    st.session_state.setdefault("aantal_meetpunten", 1)
    st.session_state.setdefault("budget_point", 1)
    st.session_state.setdefault("sweep_what", "Waarde")


def reset_quantity_table() -> None:
    """Drop the editor overlay so the next table is built from saved inputs."""
    st.session_state["_qty_names"] = None
    st.session_state.pop("quantity_editor", None)


def load_example() -> None:
    st.session_state.formule = "P = U*I"
    st.session_state.inputs = {name: dict(values) for name, values in EXAMPLE_INPUTS.items()}
    st.session_state.measurements = {}
    st.session_state.result_unit = "W"
    st.session_state.aantal_meetpunten = 1
    st.session_state.budget_point = 1
    st.session_state.formula_generation += 1
    st.session_state.sweep_bounds_for = None
    drop_quantity_widgets()
    clear_type_a_widgets()
    clear_correlation_widgets()
    assign_quantity_widgets(st.session_state.inputs)
    reset_quantity_table()


def clear_model() -> None:
    st.session_state.formule = ""
    st.session_state.inputs = {}
    st.session_state.measurements = {}
    st.session_state.result_unit = ""
    st.session_state.save_name = ""
    st.session_state.confidence = 0.95
    st.session_state.aantal_meetpunten = 1
    st.session_state.budget_point = 1
    st.session_state.formula_generation += 1
    st.session_state.sweep_bounds_for = None
    st.session_state.sweep_variable = None
    st.session_state.sweep_what = "Waarde"
    st.session_state.sweep_from = ""
    st.session_state.sweep_to = ""
    st.session_state.measurement_generation = st.session_state.get("measurement_generation", 0) + 1
    drop_quantity_widgets()
    clear_type_a_widgets()
    clear_correlation_widgets()
    reset_quantity_table()


def render_model() -> None:
    st.subheader("Meetmodel")
    with st.container(horizontal=True, gap="small"):
        st.button("Voorbeeld", on_click=load_example)
        st.button("Opnieuw beginnen", on_click=clear_model)
    st.session_state.formule = formula_input(
        st.session_state.formule,
        st.session_state.formula_generation,
    )
    st.caption(
        "Griekse tekens en het wortelteken worden op de cursorpositie ingevoegd. "
        "Aaneengesloten letters zijn één grootheid, zoals ab of ID_first. "
        "Een subscript volgt op een liggend streepje, zoals U_1 of DP_max. "
        "Een punt of een ster tussen grootheden is een vermenigvuldiging, zoals a.b of U*I. "
        "Een getal direct voor een grootheid is ook een vermenigvuldiging, zoals 2U. "
        "Een punt tussen cijfers blijft een decimaalteken, zoals 1.5. Machten schrijf je met ^. "
        "e is het getal 2,718… en pi het getal 3,141…."
    )

    formula = st.session_state.formule.strip()
    if not formula:
        st.info("Voer een formule in, bijvoorbeeld P = U*I.")
        return
    try:
        model = parse_model(formula)
    except FormulaError as exc:
        st.error(str(exc))
        return
    st.latex(model.latex)
    if model.quantities:
        st.markdown(
            "Grootheden in het model: " + ", ".join(quantity_html(name) for name in model.quantities),
            unsafe_allow_html=True,
        )
    else:
        st.caption("Deze formule heeft geen invoergrootheden.")
    st.text_input("Eenheid van het resultaat", key="result_unit")


def current_model() -> ParsedModel | None:
    formula = st.session_state.formule.strip()
    if not formula:
        return None
    try:
        return parse_model(formula)
    except FormulaError:
        return None


def render_quantity_table(model: ParsedModel) -> list[dict]:
    st.subheader("Grootheden")
    st.caption(
        "Waarde en onzekerheid mogen een getal zijn of een formule van de grootheden, "
        "bijvoorbeeld `2*U` of `0,1%*U + 0,02`. "
        "`0,5%` als onzekerheid betekent 0,5 procent van de nominale waarde van díe grootheid. "
        "k geldt alleen bij een normale verdeling en staat standaard op 2. "
        "De ingevulde onzekerheid wordt dan door k gedeeld. "
        "Bij rechthoekig en driehoekig vul je de halfbreedte a in; de standaardonzekerheid wordt a/√3 of a/√6. "
        "Bij A worden onzekerheid en vrijheidsgraden berekend. Die cellen zijn blauw en niet aan te passen. "
        "Aantal meetpunten voegt een kolom toe voor elke waarde en elke onzekerheid."
    )
    count_box, _rest = st.columns([1.1, 4])
    with count_box:
        st.number_input("Aantal meetpunten", min_value=1, max_value=MAX_POINTS, step=1, key="aantal_meetpunten")
    count = point_count()
    widths, headers, fields = quantity_layout(count)
    header = st.columns(widths, gap="small", vertical_alignment="bottom")
    for column, title in zip(header, headers):
        column.markdown(f"**{title}**")
    rows = []
    for name in model.quantities:
        ensure_quantity_fields(name)
        rows.append(render_quantity_row(name, fields, widths))
    st.session_state.inputs = {row["variabele"]: _clean_row(row) for row in rows}
    st.session_state.quantity_base = pd.DataFrame(rows)
    return rows


def render_quantity_row(name: str, fields: list[tuple[str, str, str]], widths: list[float]) -> dict:
    summaries: dict = {}
    is_type_a = canonical_type(st.session_state[field_key(name, "type")]) == "A"
    method = type_a_method(name)
    use_mean = method != "s" and bool(st.session_state.get(f"mean_{name}", True))
    if is_type_a:
        summaries, _errors = type_a_computation(name)
    locked = locked_point_columns(summaries, use_mean)
    cells = st.columns(widths, gap="small", vertical_alignment="top")
    cells[0].markdown(
        f"<div style='padding:8px 0'>{quantity_html(name)}</div>",
        unsafe_allow_html=True,
    )
    displayed = {"variabele": name}
    for cell, (column, label, kind) in zip(cells[1:], fields):
        with cell:
            if column in locked:
                value = calculated_point_text(summaries, column)
                calculated_cell(value)
            elif column == "k" and not k_is_editable(name):
                locked_cell("—")
                value = st.session_state.get(field_key(name, column), "2")
            else:
                if kind == "type":
                    value = st.selectbox(label, ["A", "B"], key=field_key(name, column), label_visibility="collapsed")
                elif kind == "distribution":
                    value = st.selectbox(label, list(DISTRIBUTIONS), key=field_key(name, column), label_visibility="collapsed")
                elif kind == "area":
                    value = st.text_area(
                        label,
                        key=field_key(name, column),
                        label_visibility="collapsed",
                        height=88,
                    )
                else:
                    value = st.text_input(label, key=field_key(name, column), label_visibility="collapsed")
                st.session_state.setdefault("quantity_typed", {}).setdefault(name, {})[column] = (
                    "" if value is None else str(value)
                )
        displayed[column] = "" if value is None else str(value)
    for point in range(1, MAX_POINTS + 1):
        for column in (value_column(point), uncertainty_column(point)):
            if column in displayed:
                continue
            key = field_key(name, column)
            if key in st.session_state:
                displayed[column] = "" if st.session_state[key] is None else str(st.session_state[key])
            else:
                displayed[column] = str(st.session_state.inputs.get(name, {}).get(column, "") or "")
    return displayed


def canonical_type(value) -> str:
    text = str(value).strip().lower().replace("type", "").strip()
    return "A" if text == "a" else "B"


def k_is_editable(name: str) -> bool:
    return (
        canonical_type(st.session_state.get(field_key(name, "type"), "B")) == "B"
        and st.session_state.get(field_key(name, "verdeling"), "Normaal") == "Normaal"
    )


def locked_cell(text: str) -> None:
    st.html(
        "<div style='background:#f4f7fb;color:#6b7280;border:1px solid #e5e7eb;"
        "border-radius:8px;padding:7px 12px;min-height:38px;line-height:22px'>"
        f"{html.escape(text)}</div>"
    )


def locked_point_columns(summaries: dict, use_mean: bool) -> set[str]:
    locked: set[str] = set()
    if any(summary is not None for summary in summaries.values()):
        locked.add("vrijheidsgraden")
    for point, summary in summaries.items():
        if summary is None:
            continue
        locked.add(uncertainty_column(point))
        if use_mean:
            locked.add(value_column(point))
    return locked


def calculated_point_text(summaries: dict, column: str) -> str:
    if column == "vrijheidsgraden":
        texts = []
        for point in range(1, point_count() + 1):
            summary = summaries.get(point)
            if summary is not None:
                texts.append(fmt(summary.degrees_of_freedom))
        unique = list(dict.fromkeys(texts))
        return unique[0] if len(unique) == 1 else " / ".join(unique)
    point = column_point(column)
    summary = summaries.get(point)
    if summary is None:
        return "—"
    if column.startswith("waarde"):
        return fmt(summary.mean)
    return fmt(summary.standard_uncertainty)


def column_point(column: str) -> int:
    if column in {"waarde", "onzekerheid"}:
        return 1
    suffix = column.rsplit("_", 1)[-1]
    return int(suffix) if suffix.isdigit() else 1


def calculated_cell(text: str) -> None:
    safe = html.escape(text)
    st.html(
        "<div style='background:#e8f1f8;color:#1f4e79;border:1px solid #c5d7e8;"
        "border-radius:8px;padding:7px 12px;min-height:38px;line-height:22px'>"
        f"{safe}</div>"
    )


def render_type_a(rows: list[dict]) -> None:
    selected = [row for row in rows if canonical_type(row["type"]) == "A"]
    if not selected:
        return
    st.subheader("Invoer bij A")
    st.caption(
        "Meetwaarden zijn optioneel. Kies een standaardafwijking met het aantal waarnemingen, "
        "typ de meetwaarden, of laad een bestand. "
        "Een pooled estimate is bij meetwaarden en bij een bestand optioneel: "
        "dan is de standaardonzekerheid s_p gedeeld door de wortel van het aantal waarnemingen."
    )
    for row in selected:
        render_type_a_quantity(str(row["variabele"]))


TYPE_A_METHODS = ("Standaardafwijking", "Meetwaarden", "Bestand")
_METHOD_CODE = {"Standaardafwijking": "s", "Meetwaarden": "reeks", "Bestand": "bestand"}
_METHOD_LABEL = {code: label for label, code in _METHOD_CODE.items()}


def type_a_method(name: str) -> str:
    label = str(st.session_state.get(f"method_{name}", "Standaardafwijking"))
    return _METHOD_CODE.get(label, "s")


def render_type_a_quantity(name: str) -> None:
    with st.container(border=True):
        st.markdown(f"**{quantity_html(name)}**", unsafe_allow_html=True)
        st.radio("Invoer", TYPE_A_METHODS, key=f"method_{name}", horizontal=True)
        method = type_a_method(name)
        if method == "s":
            render_direct_stdev(name)
        elif method == "bestand":
            render_series_input(name, from_file=True)
        else:
            render_series_input(name, from_file=False)


def render_direct_stdev(name: str) -> None:
    count = point_count()
    for point in range(1, count + 1):
        if count > 1:
            st.markdown(f"**Meetpunt {point}**")
        left, right = st.columns(2)
        stdev_label = "Standaardafwijking s" if count == 1 else f"Standaardafwijking s, meetpunt {point}"
        count_label = "Aantal waarnemingen" if count == 1 else f"Aantal waarnemingen, meetpunt {point}"
        with left:
            st.text_input(stdev_label, key=stdev_key(name, point))
        with right:
            st.text_input(count_label, key=count_key(name, point))
    st.caption("De standaardonzekerheid is de standaardafwijking gedeeld door de wortel van het aantal waarnemingen.")
    summaries, errors = type_a_computation(name)
    for point, message in errors.items():
        if message:
            prefix = f"Meetpunt {point}: " if count > 1 else ""
            st.error(prefix + message)
    ready = [(point, summary) for point, summary in summaries.items() if summary is not None]
    if not ready:
        return
    if count == 1:
        summary = ready[0][1]
        metrics = st.columns(4)
        metrics[0].metric("n", f"{summary.count}")
        metrics[1].metric("standaardafwijking s", fmt(summary.stdev or 0))
        metrics[2].metric("standaardonzekerheid u", fmt(summary.standard_uncertainty))
        metrics[3].metric("vrijheidsgraden", fmt(summary.degrees_of_freedom))
        return
    st.html(type_a_summary_table(ready))


def render_series_input(name: str, from_file: bool) -> None:
    count = point_count()
    if from_file:
        st.download_button(
            "Download voorbeeld-CSV",
            SAMPLE_CSV,
            file_name="meetwaarden.csv",
            mime="text/csv",
            key=f"sample_csv_{name}",
        )
    for point in range(1, count + 1):
        if count > 1:
            st.markdown(f"**Meetpunt {point}**")
        if from_file:
            apply_csv_upload(name, point)
            filename = str(point_bucket(st.session_state.measurements.get(name, {}), point).get("filename") or "")
            if filename:
                st.caption(f"Bestand: {filename}")
        series_label = "Meetwaarden" if count == 1 else f"Meetwaarden, meetpunt {point}"
        pooled_label = "Pooled estimate s_p" if count == 1 else f"Pooled estimate s_p, meetpunt {point}"
        dof_label = (
            "Vrijheidsgraden van de pooled estimate"
            if count == 1
            else f"Vrijheidsgraden van de pooled estimate, meetpunt {point}"
        )
        st.text_area(
            series_label,
            key=series_key(name, point),
            height=140,
            placeholder="1,98\n2,01\n1,99",
            help="Eén getal per regel, of gescheiden door spaties of puntkomma's.",
        )
        pooled_col, dof_col = st.columns(2)
        with pooled_col:
            st.text_input(pooled_label, key=pooled_key(name, point), placeholder="optioneel")
        with dof_col:
            st.text_input(dof_label, key=pooled_dof_key(name, point))
    clear_label = "Wis meetwaarden" if count == 1 else "Wis meetwaarden van alle meetpunten"
    st.button(clear_label, key=f"clear_series_{name}", on_click=clear_series, args=(name,))
    summaries, errors = type_a_computation(name)
    for point, message in errors.items():
        if message:
            prefix = f"Meetpunt {point}: " if count > 1 else ""
            st.error(prefix + message)
    use_mean = st.checkbox("Gebruik het gemiddelde als nominale waarde", value=True, key=f"mean_{name}")
    pooled_active = any(str(st.session_state.get(pooled_key(name, point), "")).strip() for point in range(1, count + 1))
    if pooled_active:
        st.caption("De standaardonzekerheid is s_p gedeeld door de wortel van het aantal waarnemingen.")
    if not pooled_active or any(not str(st.session_state.get(pooled_key(name, point), "")).strip() for point in range(1, count + 1)):
        st.checkbox(
            "Standaardonzekerheid van het gemiddelde (s/√n). Uitvinken gebruikt s zelf.",
            value=True,
            key=f"sqrtn_{name}",
        )
    stored = st.session_state.measurements.setdefault(name, {})
    stored["use_mean"] = use_mean
    stored["of_mean"] = bool(st.session_state.get(f"sqrtn_{name}", True))
    ready = [(point, summary) for point, summary in summaries.items() if summary is not None]
    if not ready:
        if not any(errors.values()):
            st.info("Voer minstens twee meetwaarden in, of één meetwaarde samen met een pooled estimate.")
        return
    if count == 1:
        summary = ready[0][1]
        values = stored.get("values") or []
        metrics = st.columns(5)
        metrics[0].metric("n", f"{summary.count}")
        metrics[1].metric("gemiddelde", fmt(summary.mean))
        metrics[2].metric("standaardafwijking s", "—" if summary.stdev is None else fmt(summary.stdev))
        metrics[3].metric("standaardonzekerheid u", fmt(summary.standard_uncertainty))
        metrics[4].metric("vrijheidsgraden", fmt(summary.degrees_of_freedom))
        if values:
            st.line_chart(pd.DataFrame({"meetwaarde": values}), height=180)
        return
    st.html(type_a_summary_table(ready, with_mean=True))
    for point, summary in ready:
        values = point_bucket(stored, point).get("values") or []
        if values:
            st.caption(f"Meetpunt {point}")
            st.line_chart(pd.DataFrame({"meetwaarde": values}), height=160)


def type_a_summary_table(ready: list[tuple[int, object]], with_mean: bool = False) -> str:
    headers = ["Meetpunt", "n"]
    if with_mean:
        headers.append("gemiddelde")
    headers.extend(["s", "u", "ν"])
    rows = []
    for point, summary in ready:
        cells = [str(point), str(summary.count)]
        if with_mean:
            cells.append(html.escape(fmt(summary.mean)))
        cells.append("—" if summary.stdev is None else html.escape(fmt(summary.stdev)))
        cells.extend(
            [
                html.escape(fmt(summary.standard_uncertainty)),
                html.escape(fmt(summary.degrees_of_freedom)),
            ]
        )
        rows.append(cells)
    return "<div style='max-width:720px'>" + html_table(headers, rows) + "</div>"


def apply_csv_upload(name: str, point: int = 1) -> None:
    generation_name = name if point == 1 else f"{name}_{point}"
    generation = st.session_state.csv_generation.get(generation_name, 0)
    upload_label = "CSV met meetwaarden" if point == 1 and point_count() == 1 else f"CSV met meetwaarden, meetpunt {point}"
    upload_key = f"csv_{name}_{generation}" if point == 1 else f"csv_{name}_{point}_{generation}"
    upload = st.file_uploader(upload_label, type=["csv", "txt"], key=upload_key)
    stored = st.session_state.measurements.setdefault(name, {})
    bucket = point_bucket(stored, point, create=True)
    if upload is not None:
        token = hashlib.md5(upload.getvalue()).hexdigest()
        if token != bucket.get("upload_token"):
            try:
                frame = read_measurement_table(upload.getvalue())
                column = richest_column(frame)
                values = numeric_column(frame, column)
            except FormulaError as exc:
                st.error(str(exc))
            else:
                bucket.update(
                    {
                        "data": upload.getvalue(),
                        "filename": upload.name,
                        "column": column,
                        "applied_column": column,
                        "upload_token": token,
                    }
                )
                st.session_state[series_key(name, point)] = "\n".join(fmt(value) for value in values)
                st.rerun()
    if not bucket.get("data"):
        return
    try:
        frame = read_measurement_table(bucket["data"])
    except FormulaError as exc:
        st.error(str(exc))
        return
    options = [str(column) for column in frame.columns]
    if len(options) < 2:
        return
    default = bucket.get("column") if bucket.get("column") in options else options[0]
    column_key = f"col_{name}_{generation}" if point == 1 else f"col_{name}_{point}_{generation}"
    column_label = "Kolom" if point_count() == 1 else f"Kolom, meetpunt {point}"
    column = st.selectbox(column_label, options, index=options.index(default), key=column_key)
    if column != bucket.get("applied_column"):
        try:
            values = numeric_column(frame, column)
        except FormulaError as exc:
            st.error(str(exc))
            return
        bucket["column"] = column
        bucket["applied_column"] = column
        st.session_state[series_key(name, point)] = "\n".join(fmt(value) for value in values)
        st.rerun()


def clear_series(name: str) -> None:
    stored = st.session_state.measurements.get(name, {})
    for point in range(1, MAX_POINTS + 1):
        st.session_state[series_key(name, point)] = ""
        st.session_state[pooled_key(name, point)] = ""
        st.session_state[pooled_dof_key(name, point)] = ""
        st.session_state[stdev_key(name, point)] = ""
        st.session_state[count_key(name, point)] = ""
        bucket = point_bucket(stored, point, create=point > 1)
        for key in ("data", "values", "upload_token", "filename", "column", "applied_column", "error"):
            bucket.pop(key, None)
        bucket["series"] = ""
        bucket["pooled"] = ""
        bucket["pooled_dof"] = ""
        bucket["stdev"] = ""
        bucket["count"] = ""
        bucket["pooled_stdev"] = None
        bucket["pooled_degrees"] = None
        bucket["direct_stdev"] = None
        bucket["direct_count"] = None
        generation_name = name if point == 1 else f"{name}_{point}"
        st.session_state.csv_generation[generation_name] = st.session_state.csv_generation.get(generation_name, 0) + 1
    st.session_state.measurements[name] = stored


def field_key(name: str, column: str) -> str:
    return f"qty_{name}_{column}"


def ensure_quantity_fields(name: str) -> None:
    saved = dict(st.session_state.inputs.get(name, {}))
    defaults = {
        "omschrijving": saved.get("omschrijving", ""),
        "waarde": saved.get("waarde", ""),
        "eenheid": saved.get("eenheid", ""),
        "type": saved.get("type", "Type B"),
        "verdeling": saved.get("verdeling", "Normaal"),
        "onzekerheid": saved.get("onzekerheid", ""),
        "k": saved.get("k", "2") or "2",
        "vrijheidsgraden": saved.get("vrijheidsgraden", "∞") or "∞",
        "opmerking": saved.get("opmerking", ""),
    }
    for point in range(2, MAX_POINTS + 1):
        defaults[value_column(point)] = saved.get(value_column(point), "")
        defaults[uncertainty_column(point)] = saved.get(uncertainty_column(point), "")
    # Remember what the user typed. Calculated Type A numbers are shown instead,
    # and must not replace those typed values when the cell becomes editable again.
    typed = st.session_state.setdefault("quantity_typed", {}).setdefault(name, {})
    for column, value in defaults.items():
        text = "" if value is None else str(value)
        typed.setdefault(column, text)
        key = field_key(name, column)
        if key not in st.session_state:
            st.session_state[key] = typed[column]
    type_key = field_key(name, "type")
    if st.session_state.get(type_key) not in ("A", "B"):
        st.session_state[type_key] = canonical_type(st.session_state.get(type_key, saved.get("type", "B")))
    if st.session_state[field_key(name, "verdeling")] not in DISTRIBUTIONS:
        st.session_state[field_key(name, "verdeling")] = "Normaal"
    stored = st.session_state.measurements.get(name, {})
    _ensure_type_a_point(name, stored, 1)
    for point in range(2, MAX_POINTS + 1):
        _ensure_type_a_point(name, point_bucket(stored, point), point)
    st.session_state.setdefault(f"mean_{name}", bool(stored.get("use_mean", True)))
    st.session_state.setdefault(f"sqrtn_{name}", bool(stored.get("of_mean", True)))
    if f"method_{name}" not in st.session_state:
        stored_method = str(stored.get("method") or "")
        if stored_method in _METHOD_LABEL:
            label = _METHOD_LABEL[stored_method]
        elif stored.get("filename"):
            label = "Bestand"
        elif stored.get("series") or stored.get("values"):
            label = "Meetwaarden"
        else:
            label = "Standaardafwijking"
        st.session_state[f"method_{name}"] = label


def _ensure_type_a_point(name: str, bucket: dict, point: int) -> None:
    key = series_key(name, point)
    if key not in st.session_state:
        if bucket.get("series"):
            st.session_state[key] = str(bucket["series"])
        elif bucket.get("values"):
            st.session_state[key] = "\n".join(fmt(float(value)) for value in bucket["values"])
        else:
            st.session_state[key] = ""
    st.session_state.setdefault(pooled_key(name, point), str(bucket.get("pooled") or ""))
    st.session_state.setdefault(pooled_dof_key(name, point), str(bucket.get("pooled_dof") or ""))
    st.session_state.setdefault(stdev_key(name, point), str(bucket.get("stdev") or ""))
    st.session_state.setdefault(count_key(name, point), str(bucket.get("count") or ""))


def type_a_computation(name: str):
    stored = st.session_state.measurements.setdefault(name, {})
    method = type_a_method(name)
    stored["method"] = method
    stored["use_mean"] = method != "s" and bool(st.session_state.get(f"mean_{name}", True))
    stored["of_mean"] = bool(st.session_state.get(f"sqrtn_{name}", True))
    summaries = {}
    errors = {}
    for point in range(1, point_count() + 1):
        bucket = point_bucket(stored, point, create=True)
        try:
            if method == "s":
                summaries[point] = _direct_type_a_summary(name, bucket, point)
            else:
                summaries[point] = _series_type_a_summary(name, bucket, point)
            errors[point] = ""
        except FormulaError as exc:
            errors[point] = str(exc)
            summaries[point] = None
            if method == "s":
                bucket["direct_stdev"] = None
                bucket["direct_count"] = None
            else:
                bucket["values"] = []
                bucket["pooled_stdev"] = None
                bucket["pooled_degrees"] = None
    stored["error"] = errors.get(1) or None
    stored["error_by_point"] = errors
    return summaries, errors


def _point_label(name: str, point: int) -> str:
    if point_count() == 1:
        return name
    return f"{name}, meetpunt {point}"


def _direct_type_a_summary(name: str, stored: dict, point: int):
    label = _point_label(name, point)
    stdev_text = str(st.session_state.get(stdev_key(name, point), ""))
    count_text = str(st.session_state.get(count_key(name, point), ""))
    stdev = optional_number(stdev_text, f"de standaardafwijking van {label}")
    count = optional_count(count_text, f"het aantal waarnemingen van {label}")
    stored["stdev"] = stdev_text.strip()
    stored["count"] = count_text.strip()
    if stdev is None or count is None:
        raise FormulaError(f"vul de standaardafwijking en het aantal waarnemingen van {label} in")
    summary = summarize_direct_stdev(stdev, count)
    stored["direct_stdev"] = stdev
    stored["direct_count"] = count
    stored["degrees_of_freedom"] = summary.degrees_of_freedom
    return summary


def _series_type_a_summary(name: str, stored: dict, point: int):
    label = _point_label(name, point)
    values = parse_number_series(str(st.session_state.get(series_key(name, point), "")))
    pooled_text = str(st.session_state.get(pooled_key(name, point), ""))
    dof_text = str(st.session_state.get(pooled_dof_key(name, point), ""))
    pooled = optional_number(pooled_text, f"de pooled estimate van {label}")
    pooled_dof = optional_number(dof_text, f"de vrijheidsgraden van de pooled estimate van {label}")
    if pooled is None:
        pooled_dof = None
    elif pooled_dof is None:
        raise FormulaError(f"vul de vrijheidsgraden van de pooled estimate van {label} in")
    of_mean = bool(st.session_state.get(f"sqrtn_{name}", True))
    summary = summarize_type_a(values, True if pooled is not None else of_mean, pooled, pooled_dof) if values else None
    if summary is None:
        raise FormulaError(f"voer meetwaarden in voor {label}")
    stored["series"] = str(st.session_state.get(series_key(name, point), ""))
    stored["pooled"] = pooled_text.strip()
    stored["pooled_dof"] = dof_text.strip()
    stored["values"] = values
    stored["pooled_stdev"] = pooled
    stored["pooled_degrees"] = pooled_dof
    stored["direct_stdev"] = None
    stored["direct_count"] = None
    stored["degrees_of_freedom"] = summary.degrees_of_freedom
    return summary


def optional_number(text: str, label: str) -> float | None:
    cleaned = text.strip().replace(",", ".")
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError as exc:
        raise FormulaError(f"{label} is geen getal") from exc
    if not math.isfinite(value):
        raise FormulaError(f"{label} moet een eindig getal zijn")
    return value


def optional_count(text: str, label: str) -> int | None:
    number = optional_number(text, label)
    if number is None:
        return None
    if number < 1 or abs(number - round(number)) > 1e-9:
        raise FormulaError(f"{label} moet een geheel getal van minstens 1 zijn")
    return int(round(number))


def assign_quantity_widgets(inputs: dict) -> None:
    typed_all: dict = {}
    for name, values in inputs.items():
        typed: dict = {}
        for column in point_field_names():
            raw = values.get(column, "")
            text = "" if raw is None else str(raw)
            if column == "type":
                text = canonical_type(text)
            if column == "k" and not text:
                text = "2"
            st.session_state[field_key(name, column)] = text
            typed[column] = text
        typed_all[name] = typed
    st.session_state.quantity_typed = typed_all


def drop_quantity_widgets() -> None:
    st.session_state.pop("quantity_typed", None)
    for key in list(st.session_state.keys()):
        if key.startswith("qty_"):
            st.session_state.pop(key, None)


def clear_type_a_widgets() -> None:
    for key in list(st.session_state.keys()):
        if key == "csv_generation":
            continue
        if key.startswith(("series_", "pooled_", "mean_", "sqrtn_", "csv_", "col_", "clear_series_", "method_", "stdev_", "count_", "sample_csv_")):
            st.session_state.pop(key, None)


def clear_correlation_widgets() -> None:
    for key in list(st.session_state.keys()):
        if key.startswith("corr_"):
            st.session_state.pop(key, None)


def correlation_key(left: str, right: str) -> str:
    return f"corr_{left}|{right}"


def render_correlations(model: ParsedModel) -> tuple[dict[tuple[str, str], float], str]:
    st.subheader("Correlaties")
    names = model.quantities
    if len(names) < 2:
        st.caption("Correlatie kan worden ingevoerd zodra het model twee grootheden heeft.")
        return {}, ""
    st.caption(
        "Vul de correlatiecoëfficiënt r in, van −1 tot 1. "
        "0 betekent dat de grootheden ongecorreleerd zijn. "
        "De waarde telt mee in het onzekerheidsbudget en in Monte Carlo. "
        "Eén correlatie geldt voor alle meetpunten."
    )
    header = st.columns([2, 2, 1.2])
    header[0].caption("Grootheid")
    header[1].caption("Grootheid")
    header[2].caption("r")
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            label, other, field = st.columns([2, 2, 1.2])
            with label:
                st.markdown(quantity_html(left), unsafe_allow_html=True)
            with other:
                st.markdown(quantity_html(right), unsafe_allow_html=True)
            with field:
                key = correlation_key(left, right)
                st.session_state.setdefault(key, "0")
                st.text_input("r", key=key, label_visibility="collapsed")
    try:
        correlations = collect_correlations(model)
        build_correlation_matrix(model.quantities, correlations)
    except FormulaError as exc:
        st.error(str(exc))
        return {}, str(exc)
    return correlations, ""


def collect_correlations(model: ParsedModel) -> dict[tuple[str, str], float]:
    found: dict[tuple[str, str], float] = {}
    names = model.quantities
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            text = str(st.session_state.get(correlation_key(left, right), "0"))
            value = parse_correlation(text, left, right)
            if value != 0:
                found[(left, right)] = value
    return found


def parse_correlation(text: str, left: str, right: str) -> float:
    cleaned = text.strip().replace(",", ".")
    if not cleaned:
        return 0.0
    try:
        value = float(cleaned)
    except ValueError as exc:
        raise FormulaError(f"de correlatie tussen {left} en {right} is geen getal") from exc
    if not math.isfinite(value) or abs(value) > 1:
        raise FormulaError(f"de correlatie tussen {left} en {right} moet tussen -1 en 1 liggen")
    return value


def render_budget(
    model: ParsedModel,
    rows: list[dict],
    correlations: dict[tuple[str, str], float],
    correlation_error: str,
) -> tuple[Budget | None, str]:
    st.subheader("Onzekerheidsbudget")
    confidence = st.selectbox(
        "Betrouwbaarheidsniveau",
        [0.95, 0.99, 0.9545],
        format_func=lambda value: {0.95: "95%", 0.99: "99%", 0.9545: "95,45% (k = 2 bij oneindig ν)"}[value],
        key="confidence",
    )
    if correlation_error:
        return None, correlation_error
    clamp_budget_point()
    found = budgets_for(model, rows, correlations)
    if point_count() > 1:
        show_result_overview(found)
    budget = found[selected_point() - 1]
    if not isinstance(budget, Budget):
        render_point_choice()
        st.error(str(budget))
        return None, str(budget)
    show_budget(budget)
    return budget, ""


def selected_point() -> int:
    count = point_count()
    try:
        point = int(st.session_state.get("budget_point", 1))
    except (TypeError, ValueError):
        point = 1
    return min(count, max(1, point))


def clamp_budget_point() -> None:
    point = selected_point()
    if st.session_state.get("budget_point") != point:
        st.session_state.budget_point = point


def render_point_choice() -> None:
    count = point_count()
    if count == 1:
        return
    clamp_budget_point()
    st.selectbox(
        "Meetpunt",
        list(range(1, count + 1)),
        format_func=lambda point: f"Meetpunt {point}",
        key="budget_point",
    )


def budgets_for(model: ParsedModel, rows: list[dict], correlations: dict[tuple[str, str], float]) -> list:
    confidence = float(st.session_state.get("confidence", 0.95))
    found: list[Budget | FormulaError] = []
    for point in range(1, point_count() + 1):
        try:
            found.append(
                evaluate(
                    model,
                    [quantity_from_row(row, point) for row in rows],
                    confidence,
                    correlations,
                )
            )
        except FormulaError as exc:
            found.append(exc)
    return found


def show_result_overview(found: list) -> None:
    unit = st.session_state.result_unit.strip()
    suffix = f" {unit}" if unit else ""
    rows = []
    for point, item in enumerate(found, start=1):
        if isinstance(item, Budget):
            relative = "—" if item.relative is None else fmt(100 * item.relative) + " %"
            rows.append(
                [
                    str(point),
                    html.escape(fmt(item.nominal) + suffix),
                    html.escape(fmt(item.combined) + suffix),
                    html.escape(fmt_sig(item.expanded) + suffix),
                    html.escape(relative),
                ]
            )
        else:
            rows.append([str(point), html.escape(str(item)), "—", "—", "—"])
    st.html(
        "<div style='max-width:760px'>"
        + html_table(["Meetpunt", "Resultaat", "uc", "U", "relatieve uc"], rows)
        + "</div>"
    )


def show_budget(budget: Budget) -> None:
    unit = st.session_state.result_unit.strip()
    suffix = f" {unit}" if unit else ""
    metrics = st.columns(4)
    metrics[0].metric(budget.output, fmt(budget.nominal) + suffix)
    metrics[1].metric("standaardonzekerheid uc", fmt(budget.combined) + suffix)
    metrics[2].metric("uitgebreide onzekerheid U", fmt_sig(budget.expanded) + suffix)
    relative = "—" if budget.relative is None else fmt(100 * budget.relative) + " %"
    metrics[3].metric("relatieve uc", relative)
    st.markdown(
        f"<p>{quantity_html(budget.output)} = {html.escape(fmt(budget.nominal))} "
        f"± {html.escape(fmt_sig(budget.expanded))}{html.escape(suffix)} "
        f"(k = {html.escape(fmt(budget.coverage_factor))}, "
        f"{html.escape(fmt(100 * budget.confidence))} %, "
        f"ν<sub>eff</sub> = {html.escape(fmt(budget.degrees_of_freedom))})</p>",
        unsafe_allow_html=True,
    )
    render_point_choice()
    budget_rows = budget_table_rows(budget)
    st.html(
        html_table(
            ["Grootheid", "Waarde", "Eenheid", "Type", "Verdeling", "Omrekening", "u", "ν", "c", "c·u", "Aandeel", "Opmerking"],
            budget_rows,
        )
    )
    if budget.correlation_terms:
        term_rows = [
            [
                f"{quantity_html(term.left)} en {quantity_html(term.right)}",
                html.escape(fmt(term.coefficient)),
                html.escape(fmt(term.contribution)),
            ]
            for term in budget.correlation_terms
        ]
        st.html(html_table(["Paar", "r", "bijdrage aan uc²"], term_rows))
        st.caption("Het aandeel telt de correlatie mee. Een negatief aandeel verkleint uc.")
    if budget.contributions:
        with st.expander("Gevoeligheidscoëfficiënten"):
            for item in budget.contributions:
                output = sympy.latex(sympy.Symbol(budget.output))
                quantity = sympy.latex(sympy.Symbol(item.name))
                st.latex(rf"\frac{{\partial {output}}}{{\partial {quantity}}} = {item.sensitivity_latex}")
    with st.expander("Rekenmethode"):
        st.markdown(
            r"""
De standaardonzekerheid van de uitkomst is

$$
u_c^2 = \sum_i c_i^2 u_i^2 + 2 \sum_{i < j} c_i c_j u_i u_j r_{ij}, \quad c_i = \frac{\partial f}{\partial x_i}
$$

beoordeeld in de nominale waarden. Zonder ingevoerde correlatie is \(r_{ij} = 0\).
De effectieve vrijheidsgraden volgen uit Welch–Satterthwaite:

$$
\nu_{\mathrm{eff}} = \frac{u_c^4}{\sum_i (c_i u_i)^4 / \nu_i}
$$

Die formule gebruikt de gecorreleerde \(u_c\) en de afzonderlijke bijdragen \(c_i u_i\).
De onzekerheid van \(r\) zelf wordt niet meegenomen.
De dekkingsfactor k is het tweezijdige kwantiel van de t-verdeling met die vrijheidsgraden.
Bij oneindig veel vrijheidsgraden is dat het normale kwantiel.
"""
        )


def render_monte_carlo(
    model: ParsedModel,
    rows: list[dict],
    budget: Budget | None,
    correlations: dict[tuple[str, str], float],
) -> MonteCarloResult | None:
    st.subheader("Monte Carlo")
    enabled = st.checkbox("Monte Carlo berekenen", key="mc_enabled")
    st.caption(
        "Extra berekening naast het GUM-budget. Elke grootheid wordt getrokken uit de gekozen verdeling, "
        "met de ingevoerde correlaties. De formule wordt voor elke trekking uitgerekend. "
        "Het gemiddelde, de standaardafwijking en het interval komen uit die uitkomsten."
        + (
            f" Deze berekening gebruikt meetpunt {selected_point()}."
            if point_count() > 1
            else ""
        )
    )
    if not enabled:
        return None
    if budget is None:
        st.caption("Monte Carlo start zodra het onzekerheidsbudget berekend kan worden.")
        return None
    choice, seed_box = st.columns(2)
    with choice:
        trials = st.selectbox(
            "Aantal trekkingen",
            [10_000, 100_000, 1_000_000],
            index=1,
            format_func=lambda value: f"{value:,}".replace(",", "."),
            key="mc_trials",
        )
    with seed_box:
        seed = int(st.number_input("Startwaarde", min_value=0, max_value=2**32 - 1, value=1, step=1, key="mc_seed"))
    st.caption("Dezelfde startwaarde geeft dezelfde trekking. Het betrouwbaarheidsniveau is dat van het budget.")
    try:
        quantities = [quantity_from_row(row, selected_point()) for row in rows]
        result = cached_monte_carlo(
            st.session_state.formule,
            _quantity_signature(quantities),
            float(st.session_state.confidence),
            int(trials),
            seed,
            _correlation_signature(correlations),
        )
    except FormulaError as exc:
        st.error(str(exc))
        return None
    show_monte_carlo(result, budget)
    return result


@st.cache_data(show_spinner="Monte Carlo berekenen…")
def cached_monte_carlo(
    formula: str,
    signature: str,
    confidence: float,
    trials: int,
    seed: int,
    correlation_signature: str,
) -> MonteCarloResult:
    quantities = []
    for record in json.loads(signature):
        if record.get("degrees_of_freedom") is None:
            record["degrees_of_freedom"] = math.inf
        quantities.append(QuantityInput(**record))
    correlations = {
        (left, right): float(value)
        for left, right, value in json.loads(correlation_signature)
    }
    return monte_carlo(parse_model(formula), quantities, confidence, trials, seed, correlations)


def _correlation_signature(correlations: dict[tuple[str, str], float]) -> str:
    items = [[left, right, value] for (left, right), value in sorted(correlations.items())]
    return json.dumps(items)


def _quantity_signature(quantities: list[QuantityInput]) -> str:
    records = []
    for item in quantities:
        records.append(
            {
                "name": item.name,
                "value_expression": item.value_expression,
                "unit": item.unit,
                "kind": item.kind,
                "distribution": item.distribution,
                "uncertainty_expression": item.uncertainty_expression,
                "coverage_factor": item.coverage_factor,
                "degrees_of_freedom": None if math.isinf(item.degrees_of_freedom) else item.degrees_of_freedom,
                "comment": "",
                "measurements": item.measurements,
                "uncertainty_of_mean": item.uncertainty_of_mean,
                "use_mean_as_value": item.use_mean_as_value,
                "pooled_stdev": item.pooled_stdev,
                "pooled_degrees_of_freedom": (
                    None if item.pooled_degrees_of_freedom is None or math.isinf(item.pooled_degrees_of_freedom)
                    else item.pooled_degrees_of_freedom
                ),
                "direct_stdev": item.direct_stdev,
                "direct_count": item.direct_count,
            }
        )
    return json.dumps(records, ensure_ascii=False)


def show_monte_carlo(result: MonteCarloResult, budget: Budget) -> None:
    unit = st.session_state.result_unit.strip()
    suffix = f" {unit}" if unit else ""
    metrics = st.columns(4)
    metrics[0].metric("gemiddelde", fmt(result.mean) + suffix)
    metrics[1].metric("standaardonzekerheid uc", fmt(result.standard_uncertainty) + suffix)
    metrics[2].metric("ondergrens", fmt(result.low) + suffix)
    metrics[3].metric("bovengrens", fmt(result.high) + suffix)
    level = fmt(100 * result.confidence)
    st.markdown(
        f"<p>{quantity_html(result.output)} ligt tussen {html.escape(fmt(result.low))} en "
        f"{html.escape(fmt(result.high))}{html.escape(suffix)} "
        f"({html.escape(level)} %). "
        f"GUM: {html.escape(fmt_gum_bound(budget.nominal, budget.expanded, False))} tot "
        f"{html.escape(fmt_gum_bound(budget.nominal, budget.expanded, True))}{html.escape(suffix)} "
        f"rond {html.escape(fmt(budget.nominal))}.</p>",
        unsafe_allow_html=True,
    )
    rejected = result.trials - result.accepted
    if rejected:
        st.caption(
            f"{_grouped(rejected)} van de {_grouped(result.trials)} trekkingen zijn weggelaten "
            "omdat de formule daar geen eindig getal gaf."
        )
    if result.heavy_tail:
        st.caption(
            "Minstens één normale of Type A-grootheid heeft 2 of minder vrijheidsgraden. "
            "De t-verdeling heeft dan geen eindige variantie, zodat uc sterk van de trekking afhangt."
        )
    show_monte_carlo_chart(result, budget, suffix.strip())
    with st.expander("Rekenmethode"):
        st.markdown(
            """
Zonder correlatie zijn de trekkingen onafhankelijk. Met een ingevoerde correlatie volgen de trekkingen die correlatie: bij normale verdelingen direct, en bij andere verdelingen via een normale copula, zodat de correlatie van de trekkingen gelijk is aan r. Het midden van elke verdeling is de nominale waarde uit het budget.

- Bij een normale verdeling met oneindig veel vrijheidsgraden is de trekking normaal met standaardafwijking u.
- Bij een normale verdeling of bij type A met eindige vrijheidsgraden wordt een t-verdeling met schaal u gebruikt.
- Bij rechthoekig is de trekking uniform tussen waarde − a en waarde + a.
- Bij driehoekig ligt de trekking tussen waarde − a en waarde + a, met de top bij de waarde.

uc is de standaardafwijking van de uitkomsten. Het interval is het tweezijdige kwantiel bij het gekozen betrouwbaarheidsniveau.
"""
        )


def show_monte_carlo_chart(result: MonteCarloResult, budget: Budget, unit: str) -> None:
    if len(result.edges) < 2:
        st.caption("Elke trekking geeft dezelfde uitkomst.")
        return
    title = result.output + (f" ({unit})" if unit else "")
    edges = result.edges
    bins = pd.DataFrame(
        {
            "links": edges[:-1],
            "rechts": edges[1:],
            "aantal": result.counts,
        }
    )
    gum_low = budget.nominal - budget.expanded
    gum_high = budget.nominal + budget.expanded
    lines = pd.DataFrame(
        {
            "positie": [result.mean, result.low, result.high, gum_low, gum_high],
            "lijn": ["gemiddelde", "Monte Carlo", "Monte Carlo", "GUM", "GUM"],
        }
    )
    span = edges[-1] - edges[0]
    pad = span * 0.08 if span else 1
    domain = [edges[0] - pad, edges[-1] + pad]
    bars = (
        alt.Chart(bins)
        .mark_bar(color="#1f4e79", opacity=0.85)
        .encode(
            x=alt.X("links:Q", title=title, scale=alt.Scale(domain=domain, zero=False)),
            x2="rechts:Q",
            y=alt.Y("aantal:Q", title="Aantal trekkingen"),
            tooltip=[
                alt.Tooltip("links:Q", title="van", format=".6g"),
                alt.Tooltip("rechts:Q", title="tot", format=".6g"),
                alt.Tooltip("aantal:Q", title="aantal"),
            ],
        )
    )
    rules = (
        alt.Chart(lines)
        .mark_rule(strokeWidth=2)
        .encode(
            x="positie:Q",
            color=alt.Color(
                "lijn:N",
                title="Lijn",
                scale=alt.Scale(
                    domain=["gemiddelde", "Monte Carlo", "GUM"],
                    range=["#1f4e79", "#b45309", "#6b7280"],
                ),
            ),
        )
    )
    st.altair_chart(alt.layer(bars, rules).properties(height=280), width="stretch")
    st.caption("Blauwe staven: verdeling van de uitkomst. Blauw: gemiddelde. Oranje: Monte Carlo-interval. Grijs: GUM-interval.")


def _grouped(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def render_sweep(
    model: ParsedModel,
    rows: list[dict],
    correlations: dict[tuple[str, str], float],
    correlation_error: str,
) -> None:
    st.subheader("Verloop")
    if not model.quantities:
        st.caption("Deze formule heeft geen invoervariabele om te variëren.")
        return
    prepare_sweep(model, rows)
    choice, what_box, start_box, stop_box = st.columns([1.7, 1.5, 1, 1])
    with choice:
        variable = st.selectbox("Invoervariabele", model.quantities, key="sweep_variable")
    with what_box:
        what_label = st.selectbox("Variëren", ["Waarde", "Onzekerheid"], key="sweep_what")
    with start_box:
        st.text_input("Van", key="sweep_from")
    with stop_box:
        st.text_input("Tot", key="sweep_to")
    what = "onzekerheid" if what_label == "Onzekerheid" else "waarde"
    if what == "onzekerheid":
        varied_text = (
            "De waarde blijft gelijk. Van en tot zijn de ingevoerde onzekerheid of halfbreedte."
        )
    else:
        varied_text = (
            "De ingevoerde onzekerheid blijft gelijk. "
            "Hangt een waarde of onzekerheid van de gekozen grootheid af, dan wordt die in elk punt opnieuw berekend."
        )
    st.caption(
        "De overige grootheden blijven op hun ingevulde waarde. "
        + varied_text
        + " Ingevoerde correlaties blijven in elk punt gelden."
        + (
            f" De vaste grootheden komen uit meetpunt {selected_point()}."
            if point_count() > 1
            else ""
        )
    )
    if correlation_error:
        st.error(correlation_error)
        return
    try:
        quantities = [quantity_from_row(row, selected_point()) for row in rows]
        start = parse_bound(st.session_state.sweep_from, "van")
        stop = parse_bound(st.session_state.sweep_to, "tot")
        step, points = range_points(start, stop)
        curve = sweep(
            model,
            quantities,
            variable,
            start,
            stop,
            st.session_state.confidence,
            correlations=correlations,
            what=what,
        )
        table = sweep(
            model,
            quantities,
            variable,
            start,
            stop,
            st.session_state.confidence,
            points=points,
            correlations=correlations,
            what=what,
        )
        formula = uncertainty_function_latex(
            model,
            quantities,
            variable,
            st.session_state.confidence,
            correlations,
            what,
        )
    except FormulaError as exc:
        st.error(str(exc))
        return
    show_sweep(model, rows, variable, curve, table, step, start, stop, formula, what)


def prepare_sweep(model: ParsedModel, rows: list[dict]) -> None:
    names = model.quantities
    chosen = st.session_state.get("sweep_variable")
    if chosen not in names:
        chosen = names[0]
        st.session_state.sweep_variable = chosen
        st.session_state.sweep_bounds_for = None
    if st.session_state.get("sweep_bounds_for") == chosen:
        return
    start, stop = default_bounds(nominal_hint(model, rows, chosen))
    st.session_state.sweep_from = start
    st.session_state.sweep_to = stop
    st.session_state.sweep_bounds_for = chosen


def nominal_hint(model: ParsedModel, rows: list[dict], name: str) -> float | None:
    try:
        budget = evaluate(model, [quantity_from_row(row, selected_point()) for row in rows], st.session_state.confidence)
    except FormulaError:
        budget = None
    if budget is not None:
        for item in budget.contributions:
            if item.name == name:
                return item.nominal
    row = next((item for item in rows if str(item["variabele"]) == name), None)
    if row is None:
        return None
    try:
        return float(str(row.get("waarde", "")).strip().replace(",", "."))
    except ValueError:
        return None


def default_bounds(nominal: float | None) -> tuple[str, str]:
    if nominal is None or not math.isfinite(nominal):
        return "0", "1"
    if nominal == 0:
        return "-1", "1"
    if nominal > 0:
        return "0", fmt(2 * nominal)
    return fmt(2 * nominal), "0"


def parse_bound(text: str, label: str) -> float:
    cleaned = text.strip().replace(",", ".")
    if not cleaned:
        raise FormulaError(f"vul de grens '{label}' van het bereik in")
    try:
        value = float(cleaned)
    except ValueError as exc:
        raise FormulaError(f"de grens '{label}' is geen getal") from exc
    if not math.isfinite(value):
        raise FormulaError(f"de grens '{label}' moet een eindig getal zijn")
    return value


def _flat(values: list[float]) -> bool:
    if len(values) < 2:
        return False
    span = max(values) - min(values)
    scale = max(1.0, max(abs(value) for value in values))
    return span <= 1e-9 * scale


def show_sweep(
    model: ParsedModel,
    rows: list[dict],
    variable: str,
    curve,
    table,
    step: float,
    start: float,
    stop: float,
    formula: str,
    what: str,
) -> None:
    unit = unit_of(rows, variable)
    result_unit = st.session_state.result_unit.strip()
    if what == "onzekerheid":
        row = next((item for item in rows if str(item["variabele"]) == variable), None)
        distribution = str(row.get("verdeling", "")) if row else ""
        axis_name = "halfbreedte" if distribution in {"Rechthoekig", "Driehoekig"} else "onzekerheid"
        x_title = f"{axis_name} van {variable}" + (f" ({unit})" if unit else "")
    else:
        x_title = variable + (f" ({unit})" if unit else "")
    y_title = model.output + (f" ({result_unit})" if result_unit else "")
    u_title = f"U ({result_unit})" if result_unit else "uitgebreide onzekerheid U"
    frame = pd.DataFrame(
        {
            "x": curve.values,
            "resultaat": curve.nominals,
            "onzekerheid": curve.expanded,
        }
    )
    hover = [
        alt.Tooltip("x:Q", title=x_title, format=".6g"),
        alt.Tooltip("resultaat:Q", title=y_title, format=".6g"),
        alt.Tooltip("onzekerheid:Q", title=u_title, format=".6g"),
    ]
    base = alt.Chart(frame).encode(x=alt.X("x:Q", title=x_title))
    result = base.mark_line(color="#1f4e79").encode(
        y=alt.Y("resultaat:Q", title=y_title, axis=alt.Axis(titleColor="#1f4e79")),
        tooltip=hover,
    )
    uncertainty = base.mark_line(color="#b45309").encode(
        y=alt.Y("onzekerheid:Q", title=u_title, axis=alt.Axis(titleColor="#b45309", orient="right")),
        tooltip=hover,
    )
    chart = alt.layer(result, uncertainty).resolve_scale(y="independent").properties(height=380)
    st.altair_chart(chart, width="stretch")
    st.latex(formula)
    if what == "onzekerheid":
        subject = "de ingevoerde onzekerheid of halfbreedte"
    else:
        subject = "de waarde van de gekozen invoervariabele"
    if r"\nu_" in formula:
        st.caption(
            f"Dit is de oranje lijn, de uitgebreide onzekerheid als functie van {subject}. "
            "k is het tweezijdige kwantiel van de t-verdeling met de getoonde vrijheidsgraden."
        )
    else:
        st.caption(f"Dit is de oranje lijn, de uitgebreide onzekerheid als functie van {subject}.")
    if what == "waarde" and _flat(curve.expanded):
        entered = ""
        row = next((item for item in rows if str(item["variabele"]) == variable), None)
        if row is not None:
            entered = str(row.get(uncertainty_column(selected_point()), "")).strip()
        fixed = f" De onzekerheid blijft {entered}." if entered else ""
        st.caption(
            "De oranje lijn is vlak, omdat die onzekerheid niet van de waarde afhangt."
            + fixed
            + " Kies Onzekerheid om de halfbreedte of de ingevoerde onzekerheid over Van–Tot te laten lopen."
        )
    st.caption(
        f"Blauwe lijn: {model.output}. Oranje lijn: uitgebreide onzekerheid bij het gekozen betrouwbaarheidsniveau."
    )
    if curve.skipped:
        st.caption(f"{curve.skipped} punten in het bereik zijn overgeslagen omdat de formule daar niet te berekenen is.")
    share = 100 * step / abs(stop - start)
    st.dataframe(
        pd.DataFrame(
            {
                x_title: [fmt(value) for value in table.values],
                y_title: [fmt(value) for value in table.nominals],
                u_title: [fmt_sig(value) for value in table.expanded],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(f"Stap {fmt(step)} ({fmt(share)}% van het bereik).")
    if table.skipped:
        st.caption(f"{table.skipped} tabelpunten zijn overgeslagen omdat de formule daar niet te berekenen is.")


def unit_of(rows: list[dict], name: str) -> str:
    row = next((item for item in rows if str(item["variabele"]) == name), None)
    if row is None:
        return ""
    return str(row.get("eenheid", "")).strip()


def quantity_from_row(row: dict, point: int = 1) -> QuantityInput:
    name = str(row["variabele"])
    kind = "A" if canonical_type(row["type"]) == "A" else "B"
    stored = st.session_state.measurements.get(name, {})
    bucket = point_bucket(stored, point)
    point_error = (stored.get("error_by_point") or {}).get(point) or (stored.get("error") if point == 1 else None)
    if kind == "A" and point_error:
        raise FormulaError(str(point_error))
    direct = kind == "A" and type_a_method(name) == "s"
    if kind == "A":
        dof = bucket.get("degrees_of_freedom", math.inf)
        dof = math.inf if dof is None else float(dof)
    else:
        dof = parse_dof(str(row.get("vrijheidsgraden", "∞")), name)
    return QuantityInput(
        name=name,
        value_expression=str(row.get(value_column(point), "")),
        unit=str(row.get("eenheid", "")),
        kind=kind,
        distribution=str(row.get("verdeling", "Normaal")),
        uncertainty_expression=str(row.get(uncertainty_column(point), "")),
        coverage_factor=parse_positive(str(row.get("k", "2")), f"k van {name}", default=2.0),
        degrees_of_freedom=dof,
        comment=str(row.get("opmerking", "")),
        measurements=None if direct or kind != "A" else bucket.get("values"),
        uncertainty_of_mean=bool(st.session_state.get(f"sqrtn_{name}", stored.get("of_mean", True))),
        use_mean_as_value=False if direct else bool(st.session_state.get(f"mean_{name}", stored.get("use_mean", True))),
        pooled_stdev=None if direct else bucket.get("pooled_stdev") if kind == "A" else None,
        pooled_degrees_of_freedom=None if direct else bucket.get("pooled_degrees") if kind == "A" else None,
        direct_stdev=bucket.get("direct_stdev") if direct else None,
        direct_count=bucket.get("direct_count") if direct else None,
    )


def parse_dof(text: str, name: str) -> float:
    cleaned = text.strip().lower().replace(" ", "")
    if cleaned in {"", "inf", "∞", "oneindig", "onbeperkt"}:
        return math.inf
    try:
        value = float(cleaned.replace(",", "."))
    except ValueError as exc:
        raise FormulaError(f"vrijheidsgraden van {name} zijn ongeldig") from exc
    if value <= 0:
        raise FormulaError(f"vrijheidsgraden van {name} moeten positief zijn")
    return value


def parse_positive(text: str, label: str, default: float) -> float:
    cleaned = text.strip()
    if not cleaned:
        return default
    try:
        value = float(cleaned.replace(",", "."))
    except ValueError as exc:
        raise FormulaError(f"{label} is ongeldig") from exc
    return value


def _clean_row(row: dict) -> dict:
    cleaned = {column: "" if row.get(column) is None else str(row.get(column)) for column in point_field_names()}
    cleaned["type"] = canonical_type(cleaned.get("type", "B"))
    return cleaned


def fmt(value: float) -> str:
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    return f"{value:.6g}".replace(".", ",")


def round_sig(value: float, digits: int = 2) -> float:
    if not math.isfinite(value) or value == 0:
        return 0.0
    number = abs(float(value))
    exponent = math.floor(math.log10(number))
    scale = 10 ** (exponent - digits + 1)
    rounded = float(f"{(round(number / scale) * scale):.12g}")
    return math.copysign(rounded, value)


def fmt_sig(value: float, digits: int = 2) -> str:
    """Round to a fixed number of significant figures, keeping trailing zeros."""
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    if not math.isfinite(value):
        return "—"
    if value == 0:
        return "0"
    rounded = round_sig(value, digits)
    exponent = math.floor(math.log10(abs(rounded)))
    if exponent >= digits - 1:
        text = f"{abs(rounded):.0f}"
    else:
        text = f"{abs(rounded):.{digits - 1 - exponent}f}"
    return ("-" if rounded < 0 else "") + text.replace(".", ",")


def fmt_gum_bound(nominal: float, expanded: float, upper: bool) -> str:
    shown = fmt_sig(expanded)
    places = _decimal_places(shown) or 0
    edge = nominal + (round_sig(expanded) if upper else -round_sig(expanded))
    return _fmt_places(edge, places)


def display_nominal(item) -> str:
    text = item.entered_value.strip()
    parsed = _typed_number(text)
    if parsed is not None and abs(parsed - item.nominal) <= max(1e-9, abs(item.nominal) * 1e-9):
        return text
    return fmt(item.nominal)


def display_standard(item) -> str:
    places = _decimal_places(item.entered_uncertainty)
    if item.kind == "A" or places is None:
        return fmt(item.standard_uncertainty)
    return _fmt_places(item.standard_uncertainty, places)


def display_product(item) -> str:
    places = _decimal_places(display_standard(item))
    if places is None:
        return fmt(item.product)
    return _fmt_places(item.product, places)


def _typed_number(text: str) -> float | None:
    cleaned = text.strip().replace(" ", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)", cleaned):
        return None
    try:
        return float(cleaned.replace(",", "."))
    except ValueError:
        return None


def _decimal_places(text: str) -> int | None:
    body = text.strip().replace(" ", "").replace("%", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)", body):
        return None
    if "," in body:
        return len(body.split(",")[-1])
    if "." in body:
        return len(body.split(".")[-1])
    return 0


def _fmt_places(value: float, places: int) -> str:
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    if not math.isfinite(value):
        return "—"
    limit = places + 4
    while places < limit:
        text = f"{value:.{places}f}"
        if abs(float(text) - value) <= max(1e-12, abs(value) * 1e-8):
            return text.replace(".", ",")
        places += 1
    return fmt(value)


def render_storage() -> None:
    pending_name = st.session_state.pop("pending_save_name", None)
    if pending_name is not None:
        st.session_state.save_name = pending_name
    st.subheader("Meting bewaren")
    notice = st.session_state.pop("storage_notice", None)
    if notice:
        st.success(notice)
    st.caption(
        "Download de meting als JSON-bestand en upload dat bestand om hem later weer te openen. "
        "Zo blijft de meting bewaard, ook wanneer de app op een website draait."
    )
    left, right = st.columns(2)
    with left:
        st.text_input("Naam", key="save_name", placeholder="bijvoorbeeld vermogen")
        st.download_button(
            "Download meting",
            data=json.dumps(measurement_payload(), ensure_ascii=False, indent=2),
            file_name=download_filename(st.session_state.get("save_name", "")),
            mime="application/json",
        )
    with right:
        generation = st.session_state.get("measurement_generation", 0)
        upload = st.file_uploader(
            "Open een meting",
            type=["json"],
            key=f"measurement_file_{generation}",
        )
        if upload is not None:
            open_uploaded_measurement(upload)


def measurement_payload() -> dict:
    return {
        "versie": 1,
        "naam": st.session_state.get("save_name", ""),
        "formule": current_formula_text(),
        "eenheid": st.session_state.get("result_unit", ""),
        "betrouwbaarheid": st.session_state.get("confidence", 0.95),
        "aantal_meetpunten": point_count(),
        "grootheden": records_for_save(),
        "type_a": type_a_for_save(),
        "correlaties": correlations_for_save(),
        "verloop": {
            "variabele": st.session_state.get("sweep_variable") or "",
            "wat": st.session_state.get("sweep_what") or "Waarde",
            "van": st.session_state.get("sweep_from", ""),
            "tot": st.session_state.get("sweep_to", ""),
        },
    }


def current_formula_text() -> str:
    """Formula text, including an edit that is not yet copied into formule."""
    generation = int(st.session_state.get("formula_generation") or 0)
    component = st.session_state.get(f"formula_{generation}")
    if isinstance(component, str):
        return component
    return str(st.session_state.get("formule", ""))


def open_uploaded_measurement(upload) -> None:
    try:
        payload = json.loads(upload.getvalue().decode("utf-8-sig"))
        apply_payload(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, KeyError) as exc:
        st.error(f"deze meting kan niet worden geopend: {exc}")
        return
    st.session_state.measurement_generation = st.session_state.get("measurement_generation", 0) + 1
    st.session_state.pending_save_name = measurement_name(upload, payload)
    st.session_state.storage_notice = f"Geopend: {upload.name}."
    st.rerun()


def apply_payload(payload: dict) -> None:
    if payload.get("versie") != 1:
        raise ValueError("onbekende bestandsversie")
    st.session_state.formule = str(payload.get("formule", ""))
    rows = payload.get("grootheden") or []
    st.session_state.inputs = {str(row["variabele"]): _clean_row(row) for row in rows}
    st.session_state.result_unit = str(payload.get("eenheid", ""))
    try:
        count = int(payload.get("aantal_meetpunten", 1))
    except (TypeError, ValueError):
        count = 1
    st.session_state.aantal_meetpunten = min(MAX_POINTS, max(1, count))
    st.session_state.budget_point = 1
    confidence = payload.get("betrouwbaarheid", 0.95)
    if confidence in (0.95, 0.99, 0.9545):
        st.session_state.confidence = confidence
    drop_quantity_widgets()
    clear_type_a_widgets()
    assign_quantity_widgets(st.session_state.inputs)
    measurements = {}
    for name, item in (payload.get("type_a") or {}).items():
        values = [float(value) for value in item.get("values", [])]
        series = str(item.get("series") or "")
        if not series and values:
            series = "\n".join(fmt(value) for value in values)
        pooled = str(item.get("pooled") or "")
        pooled_dof = str(item.get("pooled_dof") or "")
        method = str(item.get("method") or "")
        if method not in _METHOD_LABEL:
            method = "bestand" if item.get("filename") else "reeks" if series or values else "s"
        stdev = str(item.get("stdev") or "")
        count = str(item.get("count") or "")
        measurements[str(name)] = {
            "filename": str(item.get("filename") or ""),
            "column": item.get("column"),
            "values": values,
            "series": series,
            "pooled": pooled,
            "pooled_dof": pooled_dof,
            "method": method,
            "stdev": stdev,
            "count": count,
            "use_mean": bool(item.get("use_mean", True)),
            "of_mean": bool(item.get("of_mean", True)),
        }
        for point in range(2, MAX_POINTS + 1):
            extra_series = str(item.get(f"series_{point}") or "")
            extra_values = [float(value) for value in item.get(f"values_{point}", [])]
            if not extra_series and extra_values:
                extra_series = "\n".join(fmt(value) for value in extra_values)
            extra_pooled = str(item.get(f"pooled_{point}") or "")
            extra_dof = str(item.get(f"pooled_dof_{point}") or "")
            extra_stdev = str(item.get(f"stdev_{point}") or "")
            extra_count = str(item.get(f"count_{point}") or "")
            measurements[str(name)].setdefault("extra", {})[str(point)] = {
                "filename": str(item.get(f"filename_{point}") or ""),
                "values": extra_values,
                "series": extra_series,
                "pooled": extra_pooled,
                "pooled_dof": extra_dof,
                "stdev": extra_stdev,
                "count": extra_count,
            }
            st.session_state[series_key(name, point)] = extra_series
            st.session_state[pooled_key(name, point)] = extra_pooled
            st.session_state[pooled_dof_key(name, point)] = extra_dof
            st.session_state[stdev_key(name, point)] = extra_stdev
            st.session_state[count_key(name, point)] = extra_count
        st.session_state[f"series_{name}"] = series
        st.session_state[f"pooled_{name}"] = pooled
        st.session_state[f"pooled_dof_{name}"] = pooled_dof
        st.session_state[f"stdev_{name}"] = stdev
        st.session_state[f"count_{name}"] = count
        st.session_state[f"method_{name}"] = _METHOD_LABEL[method]
        st.session_state[f"mean_{name}"] = bool(item.get("use_mean", True))
        st.session_state[f"sqrtn_{name}"] = bool(item.get("of_mean", True))
        st.session_state.csv_generation[str(name)] = st.session_state.csv_generation.get(str(name), 0) + 1
    st.session_state.measurements = measurements
    clear_correlation_widgets()
    for item in payload.get("correlaties") or []:
        left = str(item.get("links") or "")
        right = str(item.get("rechts") or "")
        if left and right:
            st.session_state[correlation_key(left, right)] = str(item.get("r") or "0")
    verloop = payload.get("verloop") or {}
    variable = str(verloop.get("variabele") or "")
    st.session_state.sweep_variable = variable or None
    what = str(verloop.get("wat") or "Waarde")
    st.session_state.sweep_what = what if what in {"Waarde", "Onzekerheid"} else "Waarde"
    st.session_state.sweep_from = str(verloop.get("van", ""))
    st.session_state.sweep_to = str(verloop.get("tot", ""))
    st.session_state.sweep_bounds_for = variable or None
    st.session_state.formula_generation += 1
    reset_quantity_table()


def records_for_save() -> list[dict]:
    """Read the quantity fields from the widgets, so the latest edit is stored."""
    try:
        names = parse_model(current_formula_text()).quantities
    except FormulaError:
        names = []
    inputs = st.session_state.get("inputs", {})
    if not names:
        frame = st.session_state.get("quantity_base")
        if isinstance(frame, pd.DataFrame) and len(frame):
            names = [str(row["variabele"]) for row in frame.to_dict("records")]
        else:
            names = list(inputs)
    typed_all = st.session_state.get("quantity_typed", {})
    rows = []
    for name in names:
        saved = inputs.get(name, {})
        typed = typed_all.get(name, {}) if isinstance(typed_all, dict) else {}
        values = {}
        for column in point_field_names():
            key = field_key(name, column)
            if key in st.session_state:
                raw = st.session_state[key]
            elif column in typed:
                raw = typed[column]
            else:
                raw = saved.get(column, "")
            values[column] = "" if raw is None else str(raw)
        values["type"] = canonical_type(values.get("type", "B"))
        if not str(values.get("k", "")).strip():
            values["k"] = "2"
        rows.append({"variabele": name, **values})
    return rows


def type_a_for_save() -> dict:
    stored_sets = {}
    for name, stored in st.session_state.get("measurements", {}).items():
        method = type_a_method(name)
        record = {
            "filename": stored.get("filename") or "",
            "column": stored.get("column"),
            "method": method,
            "use_mean": bool(st.session_state.get(f"mean_{name}", stored.get("use_mean", True))),
            "of_mean": bool(st.session_state.get(f"sqrtn_{name}", stored.get("of_mean", True))),
        }
        filled = False
        for point in range(1, MAX_POINTS + 1):
            bucket = point_bucket(stored, point)
            series = str(st.session_state.get(series_key(name, point), bucket.get("series") or ""))
            pooled = str(st.session_state.get(pooled_key(name, point), bucket.get("pooled") or ""))
            pooled_dof = str(st.session_state.get(pooled_dof_key(name, point), bucket.get("pooled_dof") or ""))
            stdev_text = str(st.session_state.get(stdev_key(name, point), bucket.get("stdev") or ""))
            count_text = str(st.session_state.get(count_key(name, point), bucket.get("count") or ""))
            try:
                values = parse_number_series(series) if series.strip() else list(bucket.get("values") or [])
            except FormulaError:
                values = list(bucket.get("values") or [])
            filename = str(bucket.get("filename") or "")
            if not any((values, series.strip(), pooled.strip(), stdev_text.strip(), count_text.strip(), filename)):
                continue
            filled = True
            suffix = "" if point == 1 else f"_{point}"
            record[f"filename{suffix}"] = filename
            record[f"values{suffix}"] = [float(value) for value in values]
            record[f"series{suffix}"] = series
            record[f"pooled{suffix}"] = pooled
            record[f"pooled_dof{suffix}"] = pooled_dof
            record[f"stdev{suffix}"] = stdev_text
            record[f"count{suffix}"] = count_text
        if filled:
            stored_sets[name] = record
    return stored_sets


def correlations_for_save() -> list[dict]:
    try:
        names = parse_model(current_formula_text()).quantities
    except FormulaError:
        names = [str(row["variabele"]) for row in records_for_save()]
    stored = []
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            text = str(st.session_state.get(correlation_key(left, right), "0")).strip()
            if text in {"", "0", "0.0", "0,0"}:
                continue
            stored.append({"links": left, "rechts": right, "r": text})
    return stored


def download_filename(name: str) -> str:
    cleaned = _NAME.sub("", str(name)).strip()
    return f"{cleaned or 'meting'}.json"


def measurement_name(upload, payload: dict) -> str:
    stored = str(payload.get("naam") or "").strip()
    if stored:
        return stored
    filename = str(getattr(upload, "name", "") or "").strip()
    if filename.lower().endswith(".json"):
        filename = filename[:-5]
    return filename.strip()


def report_filename(name: str) -> str:
    cleaned = _NAME.sub("", str(name)).strip()
    return f"{cleaned or 'meetonzekerheid'}.html"


def quantity_html(name: str) -> str:
    """Show a quantity the way the formula does, with the subscript after _."""
    return latex_to_html(sympy.latex(sympy.Symbol(name)))


_LATEX_WORDS = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "log": "log",
    "exp": "exp",
    "cdot": " · ",
    "times": " × ",
    "pi": "π",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "θ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Upsilon": "Υ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
}


def latex_to_html(source: str) -> str:
    """Turn a SymPy formula into HTML that a browser and Word can both show."""
    return _finish_formula(_latex_to_html(source))


def _latex_to_html(source: str) -> str:
    parts: list[str] = []
    index = 0
    length = len(source)
    while index < length:
        if source[index].isspace():
            parts.append(" ")
            index += 1
            continue
        if source.startswith("\\frac", index):
            index += 5
            numerator, index = _latex_braces(source, index)
            denominator, index = _latex_braces(source, index)
            parts.append(f"{_atom(_latex_to_html(numerator))}/{_atom(_latex_to_html(denominator))}")
            continue
        if source.startswith("\\sqrt", index):
            index += 5
            body, index = _latex_braces(source, index)
            parts.append(f"√({_latex_to_html(body)})")
            continue
        if source.startswith("\\operatorname", index):
            index += 13
            name, index = _latex_braces(source, index)
            parts.append(html.escape(name))
            continue
        if source.startswith("\\left", index) or source.startswith("\\right", index):
            index += 5 if source.startswith("\\left", index) else 6
            if index < length and source[index] in "()|[].":
                if source[index] != ".":
                    parts.append(source[index])
                index += 1
            elif source.startswith("\\{", index) or source.startswith("\\}", index):
                parts.append(source[index + 1])
                index += 2
            continue
        if source[index] == "\\":
            end = index + 1
            while end < length and source[end].isalpha():
                end += 1
            parts.append(_LATEX_WORDS.get(source[index + 1:end], ""))
            index = end
            continue
        if source[index] in "_^" and index + 1 < length and source[index + 1] == "{":
            tag = "sub" if source[index] == "_" else "sup"
            body, index = _latex_braces(source, index + 1)
            inner = _latex_to_html(body).replace(" ", "\uE000")
            parts.append(f"<{tag}>{inner}</{tag}>")
            continue
        if source[index] == "{":
            body, index = _latex_braces(source, index)
            parts.append(_latex_to_html(body))
            continue
        if source[index] in "+-=()|,":
            parts.append(source[index])
            index += 1
            continue
        end = index + 1
        while end < length and source[end] not in "\\{}_^+-=()|, \t":
            end += 1
        parts.append(html.escape(source[index:end]))
        index = end
    return "".join(parts)


def _latex_braces(source: str, index: int) -> tuple[str, int]:
    if index >= len(source) or source[index] != "{":
        return "", index
    depth = 0
    for end in range(index, len(source)):
        if source[end] == "{":
            depth += 1
        elif source[end] == "}":
            depth -= 1
            if depth == 0:
                return source[index + 1:end], end + 1
    return source[index + 1:], len(source)


def _atom(fragment: str) -> str:
    fragment = fragment.strip()
    simple = r"[0-9A-Za-zπ.,]+(?:<su[bp]>[^<]*</su[bp]>)?|√\([^()]*\)|\|[^|]+\|"
    if re.fullmatch(simple, fragment):
        return fragment
    return f"({fragment})"


def _finish_formula(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = re.sub(r"(?<=[\w)>|])\s+(?=[\w(<√π|])", " · ", text)
    return text.replace("\uE000", " ")


def budget_table_rows(budget: Budget) -> list[list[str]]:
    return [
        [
            quantity_html(item.name),
            html.escape(display_nominal(item)),
            html.escape(item.unit),
            "A" if item.kind == "A" else "B",
            html.escape(item.distribution),
            html.escape(item.conversion),
            html.escape(display_standard(item)),
            html.escape(fmt(item.degrees_of_freedom)),
            html.escape(fmt(item.sensitivity)),
            html.escape(display_product(item)),
            html.escape(f"{item.share:.1f} %".replace(".", ",")),
            html.escape(item.comment),
        ]
        for item in budget.contributions
    ]


def html_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(title)}</th>" for title in headers)
    body = []
    for row in rows:
        cells = "".join(f"<td>{cell}</td>" for cell in row)
        body.append(f"<tr>{cells}</tr>")
    return (
        "<div style='overflow-x:auto'>"
        "<table border='1' cellspacing='0' cellpadding='4' "
        "style='border-collapse:collapse;width:100%'>"
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def render_word_button(
    model: ParsedModel | None,
    rows: list[dict],
    budget: Budget | None,
    error: str,
    monte_carlo_result: MonteCarloResult | None = None,
) -> None:
    st.download_button(
        "Download rapport",
        data=word_document(model, rows, budget, error, monte_carlo_result),
        file_name=report_filename(st.session_state.get("save_name", "")),
        mime="text/html",
        key="word_report",
    )
    st.caption("Het HTML-bestand opent in Word.")


def word_document(
    model: ParsedModel | None,
    rows: list[dict],
    budget: Budget | None,
    error: str,
    monte_carlo_result: MonteCarloResult | None = None,
) -> str:
    if not rows:
        rows = [
            {"variabele": name, **values}
            for name, values in st.session_state.get("inputs", {}).items()
        ]
    formula = st.session_state.get("formule", "")
    formula_html = latex_to_html(model.latex) if model is not None else html.escape(formula)
    unit = str(st.session_state.get("result_unit", "")).strip()
    sections = [
        "<h1>Meetonzekerheid</h1>",
        f"<p><b>Formule</b><br>{formula_html}</p>",
    ]
    found: list = []
    if model is not None and rows:
        try:
            found = budgets_for(model, rows, collect_correlations(model))
        except FormulaError as exc:
            if budget is not None:
                found = [budget]
            elif not error:
                error = str(exc)
    elif budget is not None:
        found = [budget]
    suffix = f" {html.escape(unit)}" if unit else ""
    if found:
        lines = []
        for point, item in enumerate(found, start=1):
            label = f"Meetpunt {point}: " if len(found) > 1 else ""
            if isinstance(item, Budget):
                lines.append(
                    f"{label}{quantity_html(item.output)} = "
                    f"{html.escape(fmt(item.nominal))} ± {html.escape(fmt_sig(item.expanded))}{suffix}"
                    f" (k = {html.escape(fmt(item.coverage_factor))}, "
                    f"{html.escape(fmt(100 * item.confidence))} %, "
                    f"ν<sub>eff</sub> = {html.escape(fmt(item.degrees_of_freedom))})"
                )
            else:
                lines.append(f"{label}{html.escape(str(item))}")
        sections.append("<p><b>Resultaat</b><br>" + "<br>".join(lines) + "</p>")
    elif error:
        sections.append(f"<p><b>Resultaat</b><br>{html.escape(error)}</p>")
    count = point_count()
    _widths, headers, fields = quantity_layout(count)
    quantity_rows = []
    for row in rows:
        cells = [quantity_html(str(row.get("variabele", "")))]
        for column, _label, _kind in fields:
            cells.append(html.escape(str(row.get(column, "") or "")))
        quantity_rows.append(cells)
    sections.append("<h2>Grootheden</h2>")
    sections.append(html_table(headers, quantity_rows))
    reported = [item for item in found if isinstance(item, Budget)]
    if reported:
        if model is not None and len(model.quantities) >= 2:
            pair_rows = []
            for index, left in enumerate(model.quantities):
                for right in model.quantities[index + 1 :]:
                    text = str(st.session_state.get(correlation_key(left, right), "0")).strip() or "0"
                    if text in {"0", "0.0", "0,0"}:
                        continue
                    pair_rows.append(
                        [
                            quantity_html(left),
                            quantity_html(right),
                            html.escape(text),
                        ]
                    )
            if pair_rows:
                sections.append("<h2>Correlaties</h2>")
                sections.append(html_table(["Grootheid", "Grootheid", "r"], pair_rows))
        for point, item in enumerate(found, start=1):
            if not isinstance(item, Budget):
                continue
            heading = "Onzekerheidsbudget" if len(found) == 1 else f"Onzekerheidsbudget, meetpunt {point}"
            sections.append(f"<h2>{heading}</h2>")
            sections.append(
                html_table(
                    ["Grootheid", "Waarde", "Eenheid", "Type", "Verdeling", "Omrekening", "u", "ν", "c", "c·u", "Aandeel", "Opmerking"],
                    budget_table_rows(item),
                )
            )
    if monte_carlo_result is not None:
        suffix = f" {html.escape(unit)}" if unit else ""
        sections.append("<h2>Monte Carlo</h2>")
        sections.append(
            f"<p>{_grouped(monte_carlo_result.trials)} trekkingen, startwaarde {monte_carlo_result.seed}. "
            f"Gemiddelde {html.escape(fmt(monte_carlo_result.mean))}{suffix}, "
            f"uc {html.escape(fmt(monte_carlo_result.standard_uncertainty))}{suffix}, "
            f"interval {html.escape(fmt(monte_carlo_result.low))} tot "
            f"{html.escape(fmt(monte_carlo_result.high))}{suffix} "
            f"({html.escape(fmt(100 * monte_carlo_result.confidence))} %).</p>"
        )
    body = "\n".join(sections)
    return f"""<!DOCTYPE html>
<html xmlns:o="urn:schemas-microsoft-com:office:office" xmlns:w="urn:schemas-microsoft-com:office:word" xmlns="http://www.w3.org/TR/REC-html40">
<head>
<meta http-equiv="Content-Type" content="text/html; charset=utf-8">
<meta name="ProgId" content="Word.Document">
<title>Meetonzekerheid</title>
<style>
body {{ font-family: Calibri, Arial, sans-serif; }}
table {{ border-collapse: collapse; }}
td, th {{ border: 1px solid #666666; padding: 4px 6px; vertical-align: top; }}
th {{ background: #1f4e79; color: #ffffff; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


if __name__ == "__main__":
    main()
