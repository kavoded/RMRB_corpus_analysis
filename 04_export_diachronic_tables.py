from pathlib import Path
import sqlite3
import pandas as pd


# =========================
# USER SETTINGS
# =========================
DB_PATH = Path(r"D:\HSE_new\Paper_course\Paper_2026\Analysis\emotion_analysis.db")
OUTPUT_DIR = Path(r"D:\HSE_new\Paper_course\Paper_2026\Analysis\diachronic_exports_fixed")
YEAR_FROM = 2020
YEAR_TO = 2025
TOP_N_WORDS = 20
MAX_CONTEXTS_PER_WORD = 5

POLARITY_LABELS = {
    0: "neutral",
    1: "positive",
    2: "negative",
    3: "both",
}


# =========================
# SQLITE
# =========================
def get_connection(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    return sqlite3.connect(db_path)


# =========================
# SUMMARY
# =========================
def export_yearly_summary(conn: sqlite3.Connection, output_dir: Path) -> pd.DataFrame:
    """
    Корректная сводка по годам.
    ВАЖНО:
    - document-level метрики берём ТОЛЬКО из documents
    - avg_hit_intensity считаем ОТДЕЛЬНО по emotion_hits
    """
    corpus_by_year = pd.read_sql_query(
        f"""
        SELECT
            year,
            COUNT(*) AS documents,
            SUM(total_tokens) AS total_tokens,
            SUM(emotion_tokens) AS emotion_tokens,
            ROUND(SUM(emotion_tokens) * 1000.0 / SUM(total_tokens), 4) AS emotion_per_1000,
            ROUND(AVG(avg_intensity), 4) AS avg_doc_intensity
        FROM documents
        WHERE year BETWEEN {YEAR_FROM} AND {YEAR_TO}
        GROUP BY year
        ORDER BY year
        """,
        conn,
    )

    hit_intensity_by_year = pd.read_sql_query(
        f"""
        SELECT
            d.year,
            ROUND(AVG(h.intensity), 4) AS avg_hit_intensity
        FROM emotion_hits h
        JOIN documents d ON d.doc_id = h.doc_id
        WHERE d.year BETWEEN {YEAR_FROM} AND {YEAR_TO}
        GROUP BY d.year
        ORDER BY d.year
        """,
        conn,
    )

    summary = corpus_by_year.merge(hit_intensity_by_year, on="year", how="left")

    summary["emotion_share_pct"] = (
        summary["emotion_tokens"] * 100.0 / summary["total_tokens"]
    ).round(4)

    summary["emotion_per_1000_diff"] = summary["emotion_per_1000"].diff().round(4)
    summary["emotion_per_1000_pct_change"] = (
        summary["emotion_per_1000"].pct_change() * 100
    ).round(2)

    summary.to_csv(
        output_dir / "yearly_summary_2020_2025.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return summary


# =========================
# EMOTION CATEGORIES
# =========================
def export_emotion_categories(
    conn: sqlite3.Connection,
    output_dir: Path,
    summary_df: pd.DataFrame,
) -> pd.DataFrame:
    emotion_counts = pd.read_sql_query(
        f"""
        SELECT
            d.year,
            h.emotion,
            COUNT(*) AS count
        FROM emotion_hits h
        JOIN documents d ON d.doc_id = h.doc_id
        WHERE d.year BETWEEN {YEAR_FROM} AND {YEAR_TO}
        GROUP BY d.year, h.emotion
        ORDER BY d.year, count DESC, h.emotion
        """,
        conn,
    )

    totals = summary_df[["year", "total_tokens", "emotion_tokens"]].copy()
    emotion_counts = emotion_counts.merge(totals, on="year", how="left")

    emotion_counts["per_1000_words"] = (
        emotion_counts["count"] * 1000.0 / emotion_counts["total_tokens"]
    ).round(4)

    emotion_counts["share_within_emotional_lexicon_pct"] = (
        emotion_counts["count"] * 100.0 / emotion_counts["emotion_tokens"]
    ).round(4)

    emotion_counts = emotion_counts[
        [
            "year",
            "emotion",
            "count",
            "per_1000_words",
            "share_within_emotional_lexicon_pct",
        ]
    ]

    emotion_counts.to_csv(
        output_dir / "emotion_category_by_year_long.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # wide tables
    count_wide = (
        emotion_counts.pivot(index="year", columns="emotion", values="count")
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    per_1000_wide = (
        emotion_counts.pivot(index="year", columns="emotion", values="per_1000_words")
        .fillna(0)
        .reset_index()
    )
    share_wide = (
        emotion_counts.pivot(
            index="year",
            columns="emotion",
            values="share_within_emotional_lexicon_pct",
        )
        .fillna(0)
        .reset_index()
    )

    count_wide.to_csv(
        output_dir / "emotion_category_by_year_count_wide.csv",
        index=False,
        encoding="utf-8-sig",
    )
    per_1000_wide.to_csv(
        output_dir / "emotion_category_by_year_per_1000_wide.csv",
        index=False,
        encoding="utf-8-sig",
    )
    share_wide.to_csv(
        output_dir / "emotion_category_by_year_share_pct_wide.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return emotion_counts


# =========================
# POLARITY
# =========================
def export_polarity(
    conn: sqlite3.Connection,
    output_dir: Path,
    summary_df: pd.DataFrame,
) -> pd.DataFrame:
    polarity_counts = pd.read_sql_query(
        f"""
        SELECT
            d.year,
            h.polarity,
            COUNT(*) AS count
        FROM emotion_hits h
        JOIN documents d ON d.doc_id = h.doc_id
        WHERE d.year BETWEEN {YEAR_FROM} AND {YEAR_TO}
        GROUP BY d.year, h.polarity
        ORDER BY d.year, h.polarity
        """,
        conn,
    )

    totals = summary_df[["year", "total_tokens", "emotion_tokens"]].copy()
    polarity_counts = polarity_counts.merge(totals, on="year", how="left")

    polarity_counts["polarity_label"] = (
        polarity_counts["polarity"].map(POLARITY_LABELS).fillna("unknown")
    )

    polarity_counts["per_1000_words"] = (
        polarity_counts["count"] * 1000.0 / polarity_counts["total_tokens"]
    ).round(4)

    polarity_counts["share_within_emotional_lexicon_pct"] = (
        polarity_counts["count"] * 100.0 / polarity_counts["emotion_tokens"]
    ).round(4)

    polarity_counts = polarity_counts[
        [
            "year",
            "polarity",
            "polarity_label",
            "count",
            "per_1000_words",
            "share_within_emotional_lexicon_pct",
        ]
    ]

    polarity_counts.to_csv(
        output_dir / "polarity_by_year_long.csv",
        index=False,
        encoding="utf-8-sig",
    )

    count_wide = (
        polarity_counts.pivot(index="year", columns="polarity_label", values="count")
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    per_1000_wide = (
        polarity_counts.pivot(index="year", columns="polarity_label", values="per_1000_words")
        .fillna(0)
        .reset_index()
    )
    share_wide = (
        polarity_counts.pivot(
            index="year",
            columns="polarity_label",
            values="share_within_emotional_lexicon_pct",
        )
        .fillna(0)
        .reset_index()
    )

    count_wide.to_csv(
        output_dir / "polarity_by_year_count_wide.csv",
        index=False,
        encoding="utf-8-sig",
    )
    per_1000_wide.to_csv(
        output_dir / "polarity_by_year_per_1000_wide.csv",
        index=False,
        encoding="utf-8-sig",
    )
    share_wide.to_csv(
        output_dir / "polarity_by_year_share_pct_wide.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return polarity_counts


# =========================
# TOP WORDS
# =========================
def export_top_words(conn: sqlite3.Connection, output_dir: Path) -> pd.DataFrame:
    """
    Топ эмоциональных слов по каждому году.
    Используем оконную функцию ROW_NUMBER.
    """
    query = f"""
    SELECT *
    FROM (
        SELECT
            d.year,
            h.token AS word,
            h.emotion,
            h.polarity,
            COUNT(*) AS count,
            ROUND(AVG(h.intensity), 4) AS avg_intensity,
            ROW_NUMBER() OVER (
                PARTITION BY d.year
                ORDER BY COUNT(*) DESC, h.token
            ) AS rn
        FROM emotion_hits h
        JOIN documents d ON d.doc_id = h.doc_id
        WHERE d.year BETWEEN {YEAR_FROM} AND {YEAR_TO}
        GROUP BY d.year, h.token, h.emotion, h.polarity
    ) t
    WHERE rn <= {TOP_N_WORDS}
    ORDER BY year, count DESC, word
    """

    top_words = pd.read_sql_query(query, conn)
    top_words.to_csv(
        output_dir / "top_words_by_year_top20.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return top_words


def export_contexts_for_top_words(
    conn: sqlite3.Connection,
    output_dir: Path,
    top_words_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for row in top_words_df.itertuples(index=False):
        context_df = pd.read_sql_query(
            """
            SELECT
                d.year,
                d.date,
                d.relative_path,
                h.token AS word,
                h.emotion,
                h.polarity,
                h.intensity,
                h.sentence
            FROM emotion_hits h
            JOIN documents d ON d.doc_id = h.doc_id
            WHERE d.year = ? AND h.token = ?
            ORDER BY d.date, h.hit_id
            LIMIT ?
            """,
            conn,
            params=(int(row.year), row.word, MAX_CONTEXTS_PER_WORD),
        )
        rows.append(context_df)

    if rows:
        contexts = pd.concat(rows, ignore_index=True)
    else:
        contexts = pd.DataFrame(
            columns=[
                "year",
                "date",
                "relative_path",
                "word",
                "emotion",
                "polarity",
                "intensity",
                "sentence",
            ]
        )

    contexts.to_csv(
        output_dir / "contexts_top_words_2020_2025.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return contexts


# =========================
# EXTRA TABLES
# =========================
def export_summary_extremes(summary_df: pd.DataFrame, output_dir: Path) -> None:
    if summary_df.empty:
        return

    max_idx = summary_df["emotion_per_1000"].idxmax()
    min_idx = summary_df["emotion_per_1000"].idxmin()

    max_row = summary_df.loc[max_idx]
    min_row = summary_df.loc[min_idx]

    extremes = pd.DataFrame(
        [
            {
                "metric": "max_emotion_per_1000",
                "year": int(max_row["year"]),
                "value": float(max_row["emotion_per_1000"]),
            },
            {
                "metric": "min_emotion_per_1000",
                "year": int(min_row["year"]),
                "value": float(min_row["emotion_per_1000"]),
            },
        ]
    )

    extremes.to_csv(
        output_dir / "summary_extremes.csv",
        index=False,
        encoding="utf-8-sig",
    )


# =========================
# SANITY CHECKS
# =========================
def run_sanity_checks(
    summary_df: pd.DataFrame,
    emotion_df: pd.DataFrame,
    polarity_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    problems = []

    # 1. Сумма counts по эмоциям должна совпадать с emotion_tokens по году
    emo_sum = (
        emotion_df.groupby("year", as_index=False)["count"]
        .sum()
        .rename(columns={"count": "emotion_count_sum"})
    )
    merged_emo = summary_df.merge(emo_sum, on="year", how="left")
    merged_emo["emotion_count_matches"] = (
        merged_emo["emotion_tokens"] == merged_emo["emotion_count_sum"]
    )

    for row in merged_emo.itertuples(index=False):
        if not row.emotion_count_matches:
            problems.append(
                f"[emotion count mismatch] year={row.year}: "
                f"emotion_tokens={row.emotion_tokens}, "
                f"sum(category counts)={row.emotion_count_sum}"
            )

    # 2. Сумма counts по полярности должна совпадать с emotion_tokens по году
    pol_sum = (
        polarity_df.groupby("year", as_index=False)["count"]
        .sum()
        .rename(columns={"count": "polarity_count_sum"})
    )
    merged_pol = summary_df.merge(pol_sum, on="year", how="left")
    merged_pol["polarity_count_matches"] = (
        merged_pol["emotion_tokens"] == merged_pol["polarity_count_sum"]
    )

    for row in merged_pol.itertuples(index=False):
        if not row.polarity_count_matches:
            problems.append(
                f"[polarity count mismatch] year={row.year}: "
                f"emotion_tokens={row.emotion_tokens}, "
                f"sum(polarity counts)={row.polarity_count_sum}"
            )

    # 3. Сумма долей по эмоциям должна быть ~100%
    emo_share_sum = (
        emotion_df.groupby("year", as_index=False)["share_within_emotional_lexicon_pct"]
        .sum()
        .rename(columns={"share_within_emotional_lexicon_pct": "emotion_share_sum"})
    )

    for row in emo_share_sum.itertuples(index=False):
        if abs(row.emotion_share_sum - 100) > 0.2:
            problems.append(
                f"[emotion share mismatch] year={row.year}: sum_shares={row.emotion_share_sum}"
            )

    # 4. Сумма долей по полярности должна быть ~100%
    pol_share_sum = (
        polarity_df.groupby("year", as_index=False)["share_within_emotional_lexicon_pct"]
        .sum()
        .rename(columns={"share_within_emotional_lexicon_pct": "polarity_share_sum"})
    )

    for row in pol_share_sum.itertuples(index=False):
        if abs(row.polarity_share_sum - 100) > 0.2:
            problems.append(
                f"[polarity share mismatch] year={row.year}: sum_shares={row.polarity_share_sum}"
            )

    # 5. Проверка формулы emotion_per_1000
    calc_per_1000 = (
        summary_df["emotion_tokens"] * 1000.0 / summary_df["total_tokens"]
    ).round(4)
    per_1000_ok = (calc_per_1000 == summary_df["emotion_per_1000"]).all()
    if not per_1000_ok:
        problems.append("[summary mismatch] emotion_per_1000 formula check failed")

    checks_path = output_dir / "sanity_checks.txt"
    with checks_path.open("w", encoding="utf-8") as f:
        if problems:
            f.write("SANITY CHECKS FAILED\n\n")
            for item in problems:
                f.write(item + "\n")
        else:
            f.write("All sanity checks passed.\n")


# =========================
# MAIN
# =========================
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    conn = get_connection(DB_PATH)
    try:
        summary_df = export_yearly_summary(conn, OUTPUT_DIR)
        emotion_df = export_emotion_categories(conn, OUTPUT_DIR, summary_df)
        polarity_df = export_polarity(conn, OUTPUT_DIR, summary_df)
        top_words_df = export_top_words(conn, OUTPUT_DIR)
        export_contexts_for_top_words(conn, OUTPUT_DIR, top_words_df)
        export_summary_extremes(summary_df, OUTPUT_DIR)
        run_sanity_checks(summary_df, emotion_df, polarity_df, OUTPUT_DIR)
    finally:
        conn.close()

    print("Done.")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()