#!/usr/bin/env python3
"""
Anketa „Co Čech, to muzikant“ — vizualizace (výukový skript)
============================================================

1. Načte TSV ankety.
2. Vykreslí grafy (matplotlib) a uloží jeden soubor PNG do `grafy_vystup/`.
   Používá se neinteraktivní backend (Agg) — žádné okno, žádný Tkinter.

Spuštění:  python3 anketa_grafy.py

Závislosti:  pip install -r requirements.txt

Data:  `ANKETA-Tabulka 1.tsv` ve stejné složce jako tento skript.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILE = SCRIPT_DIR / "ANKETA-Tabulka 1.tsv"

OUTPUT_DIR = SCRIPT_DIR


def load_survey_data(tsv_path: Path) -> pd.DataFrame:
    """
    Načte TSV do pandas DataFrame.

    - sep='\\t'  → sloupce jsou oddělené tabulátorem (typický export z Google Form).
    - encoding='utf-8' → čeština a emoji v buňkách.
    - quotechar a quoting řeší buňky v uvozovkách (např. seznam žánrů).
    """
    df = pd.read_csv(
        tsv_path,
        sep="\t",
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
    )
    # Někdy export přidá mezery do názvů sloupců — sjednotíme.
    df.columns = df.columns.str.strip()
    # Prázdné řádky na konci souboru → odstraníme řádky bez platného ID.
    if "ID" in df.columns:
        df = df[df["ID"].astype(str).str.strip() != ""].copy()
    return df


def clean_cell(val: object) -> str:
    """Jednotlivá buňka z exportu — odstraní NBSP a okrajové mezery."""
    s = str(val) if val is not None else ""
    return s.replace("\xa0", " ").strip()


def split_semicolon_list(val: object) -> list[str]:
    """Seznam oddělený středníkem (žánry, nástroje…)."""
    s = clean_cell(val)
    if not s or s.lower() == "nan":
        return []
    return [p.strip() for p in s.split(";") if p.strip()]


def strip_emojis(text: str) -> str:
    """Odstraní emoji a podobné symboly z textu (štítky grafů bez 🎸 …)."""
    out: list[str] = []
    for ch in text:
        o = ord(ch)
        if 0x1F300 <= o <= 0x1FFFF:
            continue
        if 0x2600 <= o <= 0x27BF:
            continue
        if o in (0xFE0F, 0x200D):
            continue
        if 0xFE00 <= o <= 0xFE0F:
            continue
        out.append(ch)
    s = "".join(out).strip()
    return " ".join(s.split())


def categorize_plays_instrument(row: pd.Series) -> str:
    """
    Sloupec „Hra na nástroj“: v datech je většinou „Ano🤭“ nebo „Ne😬“.
    Jedna odpověď je zjevně překlep („ŠÍKOVÁ“) — pokud má vyplněný typ nástroje,
    počítáme to jako „hraje“, aby graf odpovídal realitě.
    """
    raw = str(row.get("Hra na nástroj", "")).strip()
    low = raw.lower()
    if low.startswith("ano"):
        return "Hraje na nástroj"
    if low.startswith("ne"):
        return "Nehraje na nástroj"
    instruments = str(row.get("Typ nástroje", "")).strip()
    if instruments and instruments.lower() != "nan":
        return "Hraje na nástroj"
    return "Nejasné"


def categorize_sings(val: object) -> str:
    """
    Sloupec „Zpěv“ v ankety:
    - „Ano“ → obecné zpívání (mimo sprchu),
    - „Doma ve sprše“ → vlastní kategorie „Zpívá ve sprše“,
    - „Ne“ → nezpívá,
    - prázdné → neuvedeno.
    """
    s = str(val) if val is not None else ""
    # Některé exporty mají nedělitelné mezery (NBSP); sjednotíme na obyčejnou mezeru.
    s = s.replace("\xa0", " ").strip()
    if not s or s.lower() == "nan":
        return "Neuvedeno"
    if s == "Ne":
        return "Nezpívá"
    if s == "Doma ve sprše":
        return "Zpívá ve sprše"
    if s == "Ano":
        return "Zpívá"
    # Kdyby v budoucnu přibyla jiná odpověď ve formuláři, objeví se jako samostatný výsek.
    return "Zpívá (ostatní)"


def plays_inst_series(df: pd.DataFrame) -> pd.Series:
    return df.apply(categorize_plays_instrument, axis=1)


def hours_bucket_to_float(label: str) -> float | None:
    key = clean_cell(label)
    if not key:
        return None
    return {
    "Pod 2": 2.0,
    "2-3": 2.5,
    "3-4": 3.5,
    "4-5": 4.5,
    "6-7": 6.5,
    "7-8": 7.5,
    "8+": 8.0,
}.get(key)


def row_training_hours_approx(row: pd.Series) -> float | None:
    """Profesionál, jinak samouk — první neprázdný sloupec."""
    for col in (
        "Počet hodin strávených hrou - profesionál",
        "Počet hodin strávených hrou - samouk",
    ):
        v = hours_bucket_to_float(row.get(col, ""))
        if v is not None:
            return v
    return None


def value_counts_to_pie(
    counts: pd.Series,
    title: str,
    ax: Axes | None = None,
) -> Axes:
    """
    Univerzální koláč: vezme Series (index = štítky, hodnoty = počty).

    autopct='%1.1f%%' → na výsečích jsou procenta; startangle=90 je běžná volba
    pro čitelný start výsečí.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    labels = counts.index.astype(str).tolist()
    sizes = counts.values
    ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
    )
    ax.set_title(title)
    ax.axis("equal")  # kruh, ne „vajíčko“
    return ax


def draw_instrument_pie(df: pd.DataFrame, ax: Axes) -> None:
    """1. Podíl instrumentalistů (koláč)."""
    cats = plays_inst_series(df)
    counts = cats.value_counts()
    value_counts_to_pie(counts, "Instrumentalisté (podíl respondentů)", ax=ax)


def draw_singing_pie(df: pd.DataFrame, ax: Axes) -> None:
    """2. Podíl zpěváků podle odpovědí ve sloupci Zpěv (koláč)."""
    cats = df["Zpěv"].map(categorize_sings)
    counts = cats.value_counts()
    value_counts_to_pie(counts, "Zpěv (podíl respondentů)", ax=ax)


def draw_listening_frequency_pie(df: pd.DataFrame, ax: Axes) -> None:
    """3. Frekvence poslechu — jen dvě kategorie: denně vs. méně často."""
    col = "Frekvence poslechu hudby"

    def _bucket(v: object) -> str:
        c = clean_cell(v)
        return "Denně" if c == "Určitě každý den" else "Méně často než denně"

    s = df[col].map(_bucket)
    counts = s.value_counts()
    value_counts_to_pie(counts, "Frekvence poslechu hudby (zjednodušeno)", ax=ax)


def draw_listening_method_pie(df: pd.DataFrame, ax: Axes) -> None:
    """4. Způsob poslechu — sluchátka vs. vše ostatní (vč. prázdných)."""
    col = "Způsob poslechu hudby"

    def _bucket(v: object) -> str:
        return "Sluchátka" if clean_cell(v) == "Sluchátka" else "Ostatní"

    s = df[col].map(_bucket)
    counts = s.value_counts()
    value_counts_to_pie(counts, "Způsob poslechu (sluchátka vs. ostatní)", ax=ax)


def draw_instruments_share_bar(df: pd.DataFrame, ax: Axes) -> None:
    """5. Podíl zmínek nástrojů; názvy bez emoji (sloupec Typ nástroje)."""
    pieces: list[str] = []
    for cell in df["Typ nástroje"]:
        for p in split_semicolon_list(cell):
            p2 = strip_emojis(p)
            if p2:
                pieces.append(p2)
    if not pieces:
        ax.set_title("Typ nástroje — žádná data")
        return
    vc = pd.Series(pieces).value_counts()
    total = vc.sum()
    pct = (vc / total * 100).sort_values(ascending=False)
    x = range(len(pct))
    ax.bar(x, pct.values, color="steelblue")
    ax.set_xticks(list(x))
    ax.set_xticklabels([strip_emojis(str(i)) for i in pct.index], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Podíl zmínek (%)")
    ax.set_title("Nástroje (podíl zmínek v Typ nástroje)")
    ax.set_ylim(0, max(pct.values) * 1.15 + 1)


def draw_cross_inst_singer_bar(df: pd.DataFrame, ax: Axes) -> None:
    """
    6. Hraje × „zpěvák“ jen pokud Zpěv == „Ano“; „Doma ve sprše“ = nezpěvák.
    Pouze řádky Hraje / Nehraje (bez „Nejasné“).
    """
    pi = plays_inst_series(df)
    mask = pi.isin(["Hraje na nástroj", "Nehraje na nástroj"])
    sub = df.loc[mask]
    plays = pi[mask] == "Hraje na nástroj"
    singer = sub["Zpěv"].map(clean_cell) == "Ano"
    labels = [
        "Hraje + zpěv (Ano)",
        "Hraje + nezpěvák\n(vč. ve sprše, Ne, …)",
        "Nehraje + zpěv (Ano)",
        "Nehraje + nezpěvák",
    ]
    counts = [
        int((plays & singer).sum()),
        int((plays & ~singer).sum()),
        int((~plays & singer).sum()),
        int((~plays & ~singer).sum()),
    ]
    x = range(4)
    ax.bar(x, counts, color=["#2a9d8f", "#264653", "#e9c46a", "#f4a261"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Počet respondentů")
    ax.set_title("Kříž: instrumentalista × zpěvák (jen Ano = zpěvák)")


def draw_avg_genres_bar(df: pd.DataFrame, ax: Axes) -> None:
    """7. Průměrný počet žánrů (středníky ve sloupci Žánry hudby) podle hry na nástroj."""
    pi = plays_inst_series(df)
    mask = pi.isin(["Hraje na nástroj", "Nehraje na nástroj"])
    sub = df.loc[mask].copy()
    sub["_n_genres"] = sub["Žánry hudby"].map(lambda c: len(split_semicolon_list(c)))
    sub["_plays"] = pi[mask]
    grp = sub.groupby("_plays", observed=True)["_n_genres"].mean()
    order = ["Hraje na nástroj", "Nehraje na nástroj"]
    heights = [float(grp.get(k, float("nan"))) for k in order]
    labels_short = ["Hraje", "Nehraje"]
    x = range(len(order))
    ax.bar(x, heights, color=["#457b9d", "#e63946"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels_short)
    ax.set_ylabel("Průměr počtu žánrů na respondenta")
    ax.set_title("Průměrný počet žánrů: instrumentalisté vs ne")


def draw_zus_hours_bar(df: pd.DataFrame, ax: Axes) -> None:
    """
    8. Pouze instrumentalisté (Hraje na nástroj): hodiny cvičení bereme jen z těchto řádků.
    ZUŠ = přesně „Ano“ v „Návštěva kroužku/ZUŠ - hra“; jinak bez ZUŠ.
    Průměr z kategorií profesionál / samouk (prázdné hodiny se do průměru nepočítají).
    """
    pi = plays_inst_series(df)
    inst = df.loc[pi == "Hraje na nástroj"].copy()
    col_zus = "Návštěva kroužku/ZUŠ - hra"
    is_zus = inst[col_zus].map(clean_cell) == "Ano"
    hours = inst.apply(row_training_hours_approx, axis=1)
    inst = inst.assign(_h=hours)
    m_zus = inst.loc[is_zus & inst["_h"].notna(), "_h"].mean()
    m_other = inst.loc[~is_zus & inst["_h"].notna(), "_h"].mean()
    labels = ["ZUŠ (odpověď Ano)", "Bez ZUŠ (ostatní odpovědi)"]
    heights = [
        float(m_zus) if pd.notna(m_zus) else 0.0,
        float(m_other) if pd.notna(m_other) else 0.0,
    ]
    x = range(2)
    ax.bar(x, heights, color=["#6a4c93", "#1982c4"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Průměr odhadnutých hodin týdně")
    ax.set_title(
        "Pouze instrumentalisté: průměr hodin cvičení (ZUŠ vs. bez; prázdné vynechány)"
    )


# Pořadí podle todo.md — přidej řádek (název, funkce).
CHART_BUILDERS: list[tuple[str, Callable[[pd.DataFrame, Axes], None]]] = [
    ("Instrumentalisté", draw_instrument_pie),
    ("Zpěv", draw_singing_pie),
    ("Frekvence poslechu", draw_listening_frequency_pie),
    ("Způsob poslechu", draw_listening_method_pie),
    ("Nástroje (sloupcový)", draw_instruments_share_bar),
    ("Kříž inst. × zpěv", draw_cross_inst_singer_bar),
    ("Průměr žánrů", draw_avg_genres_bar),
    ("ZUŠ × hodiny", draw_zus_hours_bar),
]


def build_survey_figure(df: pd.DataFrame) -> Figure:
    """Jedna Figure — všechny grafy pod sebou (sloupec subplotů)."""
    n = len(CHART_BUILDERS)
    # Nižší výška na subplot — u více grafů jinak obří soubor / okno.
    fig, axes = plt.subplots(n, 1, figsize=(9, max(5.0, 4.0 * n)), squeeze=False)
    for ax, (_, draw_fn) in zip(axes.ravel(), CHART_BUILDERS):
        draw_fn(df, ax)
    fig.tight_layout()
    return fig


def save_figure(fig: Figure, stem: str) -> Path:
    """Uloží PNG do OUTPUT_DIR (složka se vytvoří, pokud chybí)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{stem}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def main() -> None:
    """Načte data, uloží `grafy_vystup/prehled_vsechny_grafy.png`, uvolní paměť."""
    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            f"Nenašel jsem datový soubor: {DATA_FILE}\n"
            "Zkontroluj, že TSV leží ve stejné složce jako anketa_grafy.py."
        )

    df = load_survey_data(DATA_FILE)
    print(f"Načteno {len(df)} odpovědí, sloupce: {list(df.columns[:5])}…")

    fig = build_survey_figure(df)
    out = save_figure(fig, "prehled_vsechny_grafy")
    print(f"Uloženo: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
