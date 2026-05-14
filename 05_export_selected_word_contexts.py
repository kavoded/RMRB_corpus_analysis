from __future__ import annotations

import csv
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from tqdm import tqdm

try:
    import jieba
except ImportError as exc:
    raise ImportError(
        "Package 'jieba' is not installed. Run: pip install -r requirements.txt"
    ) from exc


# =========================
# USER SETTINGS
# =========================
# Replace these paths in PyCharm before running.
CORPUS_ROOT = Path(r"D:\Prog\Pycharm\Corpus\raw\Raw_2020-2025")
DLUT_XLSX = Path(r"D:\HSE_new\Paper_course\Paper_2026\DLUT\DLUT\DLUT.xlsx")
OUTPUT_DIR = Path(r"D:\HSE_new\Paper_course\Paper_2026\Analysis")
DB_PATH = OUTPUT_DIR / "emotion_analysis.db"

# How many top words to save for each year.
TOP_N_WORDS_PER_YEAR = 20
# How many context examples to save for each top word.
MAX_CONTEXTS_PER_WORD = 5
# Re-create the database from scratch on every run.
RESET_DB_ON_EACH_RUN = True

# Words for contextual analysis in section 2.5
CONTEXT_TARGET_WORDS = ["发展", "建设", "创新", "推进", "重要", "坚持"]

# Window size for left/right context in contextual analysis
CONTEXT_WINDOW = 5

# How many real examples to save for each selected word
MAX_CONTEXT_ROWS_PER_WORD = 200

# How many top collocates to save for each selected word
TOP_COLLOCATES_PER_WORD = 30

# Basic stopwords for collocate cleanup
COLLOCATE_STOPWORDS = {
    "的", "了", "和", "是", "在", "对", "与", "及", "并", "就", "也", "都", "而",
    "把", "将", "为", "以", "于", "中", "上", "下", "后", "前", "等", "更", "最",
    "一个", "一种", "我们", "你们", "他们", "她们", "它们"
}


# =========================
# HELPERS
# =========================
PATH_RE = re.compile(
    r"(?P<year>\d{4})/(?P<year_month>\d{4}-\d{2})/(?P<date>\d{8})/(?P<filename>(?P=date)-(?P<page>\d{2})-(?P<article>\d{2})\.txt)$"
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；!?;])")
SPACE_RE = re.compile(r"\s+")
ENCODINGS = ["utf-8", "utf-8-sig", "gb18030", "gbk"]


def read_text_with_fallback(path: Path) -> str:
    for enc in ENCODINGS:
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def clean_text(text: str) -> str:
    text = text.replace("\ufeff", "")
    text = text.replace("\u3000", " ")
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    parts = SENTENCE_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p and p.strip()]


def is_valid_token(token: str) -> bool:
    token = token.strip()
    if not token:
        return False
    if re.fullmatch(r"[\W_]+", token, flags=re.UNICODE):
        return False
    return True


def tokenize_like_corpus(sentence: str) -> List[str]:
    return [tok.strip() for tok in jieba.lcut(sentence) if is_valid_token(tok)]


def extract_context_window(
    tokens: List[str],
    token_index: int,
    window: int,
) -> Tuple[str, str, str, str]:
    """
    token_index is 1-based, exactly as stored in emotion_hits.
    Returns:
        left_context, keyword, right_context, context_window_string
    """
    idx = token_index - 1
    if idx < 0 or idx >= len(tokens):
        return "", "", "", ""

    keyword = tokens[idx]
    left = tokens[max(0, idx - window): idx]
    right = tokens[idx + 1: idx + 1 + window]

    left_context = " ".join(left)
    right_context = " ".join(right)
    context_window = " | ".join(left + [f"[{keyword}]"] + right)
    return left_context, keyword, right_context, context_window


def parse_metadata(corpus_root: Path, file_path: Path) -> Optional[dict]:
    rel = file_path.relative_to(corpus_root).as_posix()
    match = PATH_RE.match(rel)
    if not match:
        return None

    data = match.groupdict()
    date = data["date"]
    return {
        "relative_path": rel,
        "filename": data["filename"],
        "year": int(data["year"]),
        "month": int(date[4:6]),
        "day": int(date[6:8]),
        "date": f"{date[:4]}-{date[4:6]}-{date[6:8]}",
        "page_no": int(data["page"]),
        "article_no": int(data["article"]),
    }


# =========================
# DLUT
# =========================
def load_dlut_dictionary(dlut_xlsx: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads DLUT from Sheet1.

    IMPORTANT LOGIC FOR THIS PROJECT:
    - auxiliary emotion (辅助情感分类) is ignored;
    - a word is kept if it has only ONE unique main emotion (情感分类);
    - if the same word has several different main emotions, it is excluded;
    - for kept words, we take the FIRST row in dictionary order as the source
      of intensity/polarity/main emotion.
    """
    df = pd.read_excel(dlut_xlsx, sheet_name="Sheet1")

    required = ["词语", "情感分类", "强度", "极性"]
    optional = ["词义序号", "辅助情感分类"]

    for col in required:
        if col not in df.columns:
            raise KeyError(f"DLUT file does not contain required column: {col}")

    for col in optional:
        if col not in df.columns:
            df[col] = None

    df = df[["词语", "词义序号", "情感分类", "强度", "极性", "辅助情感分类"]].copy()
    df = df.rename(
        columns={
            "词语": "word",
            "词义序号": "sense_id",
            "情感分类": "emotion",
            "强度": "intensity",
            "极性": "polarity",
            "辅助情感分类": "aux_emotion",
        }
    )

    df["word"] = df["word"].fillna("").astype(str).str.strip()
    df["emotion"] = df["emotion"].fillna("").astype(str).str.strip()
    df["aux_emotion"] = df["aux_emotion"].fillna("").astype(str).str.strip()

    bad_text_values = {"", "nan", "None", "<NA>", "NaN", "NONE"}
    df = df[~df["word"].isin(bad_text_values)]
    df = df[~df["emotion"].isin(bad_text_values)]

    df["intensity"] = pd.to_numeric(df["intensity"], errors="coerce")
    df["polarity"] = pd.to_numeric(df["polarity"], errors="coerce")
    df["sense_id_num"] = pd.to_numeric(df["sense_id"], errors="coerce")
    df = df.dropna(subset=["intensity", "polarity"])
    df["polarity"] = df["polarity"].astype(int)

    grouped = df.groupby("word").agg(
        n_main_emotions=("emotion", "nunique"),
        emotions_list=("emotion", lambda x: " | ".join(sorted({str(v) for v in x if str(v).strip()}))),
        n_rows=("word", "size"),
    ).reset_index()

    ambiguous_df = grouped[grouped["n_main_emotions"] > 1].copy()
    ambiguous_words = set(ambiguous_df["word"].tolist())

    filtered = df[~df["word"].isin(ambiguous_words)].copy()

    filtered = filtered.reset_index().rename(columns={"index": "original_order"})
    filtered = filtered.sort_values(
        by=["word", "sense_id_num", "original_order"],
        ascending=[True, True, True],
        na_position="last",
    )
    filtered = filtered.drop_duplicates(subset=["word"], keep="first")

    cleaned = filtered[["word", "emotion", "intensity", "polarity", "aux_emotion", "sense_id"]].copy()
    cleaned = cleaned.sort_values("word").reset_index(drop=True)

    ambiguous_export = ambiguous_df[["word", "n_main_emotions", "emotions_list", "n_rows"]].sort_values("word").reset_index(drop=True)
    return cleaned, ambiguous_export


def build_dlut_lookup(dlut_df: pd.DataFrame) -> Dict[str, dict]:
    lookup: Dict[str, dict] = {}
    for row in dlut_df.itertuples(index=False):
        lookup[row.word] = {
            "emotion": row.emotion,
            "intensity": float(row.intensity),
            "polarity": int(row.polarity),
        }
    return lookup


def add_words_to_jieba(dlut_df: pd.DataFrame) -> None:
    for word in dlut_df["word"].tolist():
        jieba.add_word(word)


# =========================
# SQLITE
# =========================
def get_connection(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_database(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS dlut_words (
            word TEXT PRIMARY KEY,
            emotion TEXT NOT NULL,
            intensity REAL NOT NULL,
            polarity INTEGER NOT NULL,
            aux_emotion TEXT,
            sense_id TEXT
        );

        CREATE TABLE IF NOT EXISTS documents (
            doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
            relative_path TEXT NOT NULL UNIQUE,
            filename TEXT NOT NULL,
            date TEXT NOT NULL,
            year INTEGER NOT NULL,
            month INTEGER NOT NULL,
            day INTEGER NOT NULL,
            page_no INTEGER NOT NULL,
            article_no INTEGER NOT NULL,
            char_count INTEGER NOT NULL,
            sentence_count INTEGER NOT NULL,
            total_tokens INTEGER NOT NULL,
            emotion_tokens INTEGER NOT NULL,
            emotion_per_1000 REAL NOT NULL,
            avg_intensity REAL
        );

        CREATE TABLE IF NOT EXISTS emotion_hits (
            hit_id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL,
            sentence_id INTEGER NOT NULL,
            token_index INTEGER NOT NULL,
            token TEXT NOT NULL,
            emotion TEXT NOT NULL,
            polarity INTEGER NOT NULL,
            intensity REAL NOT NULL,
            sentence TEXT NOT NULL,
            FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
        );

        CREATE INDEX IF NOT EXISTS idx_documents_year ON documents(year);
        CREATE INDEX IF NOT EXISTS idx_hits_doc_id ON emotion_hits(doc_id);
        CREATE INDEX IF NOT EXISTS idx_hits_token ON emotion_hits(token);
        CREATE INDEX IF NOT EXISTS idx_hits_emotion ON emotion_hits(emotion);
        CREATE INDEX IF NOT EXISTS idx_hits_polarity ON emotion_hits(polarity);
        """
    )
    conn.commit()


def reset_database(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DELETE FROM emotion_hits;
        DELETE FROM documents;
        DELETE FROM dlut_words;
        DELETE FROM sqlite_sequence WHERE name IN ('emotion_hits', 'documents');
        """
    )
    conn.commit()


def insert_dlut_words(conn: sqlite3.Connection, dlut_df: pd.DataFrame) -> None:
    safe_df = dlut_df.copy()

    safe_df["word"] = safe_df["word"].fillna("").astype(str).str.strip()
    safe_df["emotion"] = safe_df["emotion"].fillna("").astype(str).str.strip()
    safe_df["aux_emotion"] = safe_df["aux_emotion"].fillna("").astype(str).str.strip()

    bad_text_values = {"", "nan", "None", "<NA>", "NaN", "NONE"}
    safe_df = safe_df[~safe_df["word"].isin(bad_text_values)]
    safe_df = safe_df[~safe_df["emotion"].isin(bad_text_values)]
    safe_df = safe_df.dropna(subset=["intensity", "polarity"])

    rows = [
        (
            row.word,
            row.emotion,
            float(row.intensity),
            int(row.polarity),
            row.aux_emotion,
            "" if pd.isna(row.sense_id) else str(row.sense_id),
        )
        for row in safe_df.itertuples(index=False)
    ]

    conn.executemany(
        """
        INSERT OR REPLACE INTO dlut_words
        (word, emotion, intensity, polarity, aux_emotion, sense_id)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()


# =========================
# CORPUS PROCESSING
# =========================
def process_corpus(
    conn: sqlite3.Connection,
    corpus_root: Path,
    dlut_lookup: Dict[str, dict],
    output_dir: Path,
) -> None:
    txt_files = sorted(corpus_root.rglob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found under: {corpus_root}")

    skipped_files: List[str] = []

    for file_path in tqdm(txt_files, desc="Processing corpus"):
        meta = parse_metadata(corpus_root, file_path)
        if meta is None:
            skipped_files.append(file_path.as_posix())
            continue

        text = clean_text(read_text_with_fallback(file_path))
        sentences = split_sentences(text)

        total_tokens = 0
        emotion_tokens = 0
        intensities: List[float] = []
        hit_rows: List[tuple] = []

        for sentence_id, sentence in enumerate(sentences, start=1):
            tokens = [tok.strip() for tok in jieba.lcut(sentence) if is_valid_token(tok)]
            total_tokens += len(tokens)

            for token_index, token in enumerate(tokens, start=1):
                info = dlut_lookup.get(token)
                if info is None:
                    continue

                emotion_tokens += 1
                intensities.append(info["intensity"])
                hit_rows.append(
                    (
                        sentence_id,
                        token_index,
                        token,
                        info["emotion"],
                        int(info["polarity"]),
                        float(info["intensity"]),
                        sentence,
                    )
                )

        avg_intensity = round(sum(intensities) / len(intensities), 4) if intensities else None
        emotion_per_1000 = round((emotion_tokens / total_tokens) * 1000, 4) if total_tokens else 0.0

        cur = conn.execute(
            """
            INSERT INTO documents (
                relative_path, filename, date, year, month, day,
                page_no, article_no, char_count, sentence_count,
                total_tokens, emotion_tokens, emotion_per_1000, avg_intensity
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta["relative_path"],
                meta["filename"],
                meta["date"],
                meta["year"],
                meta["month"],
                meta["day"],
                meta["page_no"],
                meta["article_no"],
                len(text),
                len(sentences),
                total_tokens,
                emotion_tokens,
                emotion_per_1000,
                avg_intensity,
            ),
        )
        doc_id = cur.lastrowid

        if hit_rows:
            conn.executemany(
                """
                INSERT INTO emotion_hits (
                    doc_id, sentence_id, token_index, token,
                    emotion, polarity, intensity, sentence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(doc_id, *row) for row in hit_rows],
            )

        conn.commit()

    skipped_path = output_dir / "skipped_files.csv"
    with skipped_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file_path"])
        for item in skipped_files:
            writer.writerow([item])


# =========================
# EXPORTS
# =========================
def export_tables(conn: sqlite3.Connection, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    dlut_df = pd.read_sql_query(
        """
        SELECT word, emotion, intensity, polarity, aux_emotion, sense_id
        FROM dlut_words
        ORDER BY word
        """,
        conn,
    )
    dlut_df.to_csv(output_dir / "dlut_cleaned.csv", index=False, encoding="utf-8-sig")

    doc_df = pd.read_sql_query(
        """
        SELECT doc_id, relative_path, filename, date, year, month, day,
               page_no, article_no, char_count, sentence_count,
               total_tokens, emotion_tokens, emotion_per_1000, avg_intensity
        FROM documents
        ORDER BY date, page_no, article_no
        """,
        conn,
    )
    doc_df.to_csv(output_dir / "doc_stats.csv", index=False, encoding="utf-8-sig")

    corpus_by_year = pd.read_sql_query(
        """
        SELECT year,
               COUNT(*) AS documents,
               SUM(total_tokens) AS total_tokens,
               SUM(emotion_tokens) AS emotion_tokens,
               ROUND(SUM(emotion_tokens) * 1000.0 / SUM(total_tokens), 4) AS emotion_per_1000,
               ROUND(AVG(avg_intensity), 4) AS avg_doc_intensity
        FROM documents
        GROUP BY year
        ORDER BY year
        """,
        conn,
    )

    hit_intensity_by_year = pd.read_sql_query(
        """
        SELECT d.year,
               ROUND(AVG(h.intensity), 4) AS avg_hit_intensity
        FROM emotion_hits h
        JOIN documents d ON d.doc_id = h.doc_id
        GROUP BY d.year
        ORDER BY d.year
        """,
        conn,
    )

    corpus_stats = corpus_by_year.merge(hit_intensity_by_year, on="year", how="left")
    corpus_stats.to_csv(output_dir / "corpus_stats_by_year.csv", index=False, encoding="utf-8-sig")

    emotion_counts = pd.read_sql_query(
        """
        SELECT d.year, h.emotion, COUNT(*) AS count
        FROM emotion_hits h
        JOIN documents d ON d.doc_id = h.doc_id
        GROUP BY d.year, h.emotion
        ORDER BY d.year, count DESC, h.emotion
        """,
        conn,
    )
    total_tokens_by_year = corpus_stats[["year", "total_tokens"]].copy()
    emotion_counts = emotion_counts.merge(total_tokens_by_year, on="year", how="left")
    emotion_counts["per_1000_words"] = (emotion_counts["count"] * 1000 / emotion_counts["total_tokens"]).round(4)
    emotion_counts = emotion_counts[["year", "emotion", "count", "per_1000_words"]]
    emotion_counts.to_csv(output_dir / "emotion_category_by_year.csv", index=False, encoding="utf-8-sig")

    polarity_counts = pd.read_sql_query(
        """
        SELECT d.year, h.polarity, COUNT(*) AS count
        FROM emotion_hits h
        JOIN documents d ON d.doc_id = h.doc_id
        GROUP BY d.year, h.polarity
        ORDER BY d.year, count DESC, h.polarity
        """,
        conn,
    )
    polarity_counts = polarity_counts.merge(total_tokens_by_year, on="year", how="left")
    polarity_counts["per_1000_words"] = (polarity_counts["count"] * 1000 / polarity_counts["total_tokens"]).round(4)
    polarity_counts = polarity_counts[["year", "polarity", "count", "per_1000_words"]]
    polarity_counts.to_csv(output_dir / "polarity_by_year.csv", index=False, encoding="utf-8-sig")

    top_words = pd.read_sql_query(
        """
        SELECT d.year, h.token AS word, h.emotion, h.polarity,
               COUNT(*) AS count,
               ROUND(AVG(h.intensity), 4) AS avg_intensity
        FROM emotion_hits h
        JOIN documents d ON d.doc_id = h.doc_id
        GROUP BY d.year, h.token, h.emotion, h.polarity
        ORDER BY d.year, count DESC, h.token
        """,
        conn,
    )
    top_words = (
        top_words.groupby("year", group_keys=False)
        .head(TOP_N_WORDS_PER_YEAR)
        .reset_index(drop=True)
    )
    top_words.to_csv(output_dir / "top_words_by_year.csv", index=False, encoding="utf-8-sig")

    context_rows = []
    for row in top_words.itertuples(index=False):
        context_df = pd.read_sql_query(
            """
            SELECT d.year, d.date, d.relative_path,
                   h.token AS word, h.emotion, h.polarity, h.intensity,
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
        context_rows.append(context_df)

    if context_rows:
        contexts_df = pd.concat(context_rows, ignore_index=True)
    else:
        contexts_df = pd.DataFrame(
            columns=["year", "date", "relative_path", "word", "emotion", "polarity", "intensity", "sentence"]
        )
    contexts_df.to_csv(output_dir / "contexts_top_words.csv", index=False, encoding="utf-8-sig")


def export_context_analysis(
    conn: sqlite3.Connection,
    output_dir: Path,
    target_words: List[str],
    context_window: int = CONTEXT_WINDOW,
    max_context_rows_per_word: int = MAX_CONTEXT_ROWS_PER_WORD,
    top_collocates_per_word: int = TOP_COLLOCATES_PER_WORD,
) -> None:
    """
    Additional export for section 2.5:
    - summary of selected words
    - real contexts for selected words
    - top collocates in +/- N window
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if not target_words:
        return

    placeholders = ",".join("?" for _ in target_words)

    # 1) Summary for selected words
    summary_df = pd.read_sql_query(
        f"""
        SELECT
            h.token AS word,
            h.emotion,
            h.polarity,
            COUNT(*) AS count,
            ROUND(AVG(h.intensity), 4) AS avg_intensity,
            COUNT(DISTINCT h.doc_id) AS documents_with_word
        FROM emotion_hits h
        WHERE h.token IN ({placeholders})
        GROUP BY h.token, h.emotion, h.polarity
        ORDER BY count DESC, h.token
        """,
        conn,
        params=target_words,
    )
    summary_df.to_csv(output_dir / "selected_words_summary.csv", index=False, encoding="utf-8-sig")

    # 2) All hits for selected words
    hits_df = pd.read_sql_query(
        f"""
        SELECT
            d.year,
            d.date,
            d.relative_path,
            h.doc_id,
            h.hit_id,
            h.sentence_id,
            h.token_index,
            h.token AS word,
            h.emotion,
            h.polarity,
            h.intensity,
            h.sentence
        FROM emotion_hits h
        JOIN documents d ON d.doc_id = h.doc_id
        WHERE h.token IN ({placeholders})
        ORDER BY h.token, d.date, h.hit_id
        """,
        conn,
        params=target_words,
    )

    context_rows = []
    collocate_counter: Dict[str, Counter] = {word: Counter() for word in target_words}
    left_counter: Dict[str, Counter] = {word: Counter() for word in target_words}
    right_counter: Dict[str, Counter] = {word: Counter() for word in target_words}
    saved_contexts_per_word = {word: 0 for word in target_words}

    for row in hits_df.itertuples(index=False):
        tokens = tokenize_like_corpus(row.sentence)

        if row.token_index < 1 or row.token_index > len(tokens):
            continue

        left_context, keyword, right_context, context_window_str = extract_context_window(
            tokens=tokens,
            token_index=int(row.token_index),
            window=context_window,
        )

        if not keyword:
            continue

        idx = int(row.token_index) - 1
        left_tokens = tokens[max(0, idx - context_window): idx]
        right_tokens = tokens[idx + 1: idx + 1 + context_window]

        for tok in left_tokens:
            if tok != row.word and tok not in COLLOCATE_STOPWORDS and is_valid_token(tok):
                collocate_counter[row.word][tok] += 1
                left_counter[row.word][tok] += 1

        for tok in right_tokens:
            if tok != row.word and tok not in COLLOCATE_STOPWORDS and is_valid_token(tok):
                collocate_counter[row.word][tok] += 1
                right_counter[row.word][tok] += 1

        if saved_contexts_per_word[row.word] < max_context_rows_per_word:
            context_rows.append(
                {
                    "year": row.year,
                    "date": row.date,
                    "relative_path": row.relative_path,
                    "doc_id": row.doc_id,
                    "hit_id": row.hit_id,
                    "sentence_id": row.sentence_id,
                    "token_index": row.token_index,
                    "word": row.word,
                    "emotion": row.emotion,
                    "polarity": row.polarity,
                    "intensity": row.intensity,
                    "left_context": left_context,
                    "keyword": keyword,
                    "right_context": right_context,
                    "context_window": context_window_str,
                    "sentence": row.sentence,
                }
            )
            saved_contexts_per_word[row.word] += 1

    contexts_df = pd.DataFrame(context_rows)
    contexts_df.to_csv(output_dir / "selected_words_contexts.csv", index=False, encoding="utf-8-sig")

    collocate_rows = []
    for word in target_words:
        for collocate, count in collocate_counter[word].most_common(top_collocates_per_word):
            collocate_rows.append(
                {
                    "word": word,
                    "collocate": collocate,
                    "count_total": count,
                    "count_left": left_counter[word][collocate],
                    "count_right": right_counter[word][collocate],
                }
            )

    collocates_df = pd.DataFrame(collocate_rows)
    collocates_df.to_csv(output_dir / "selected_words_collocates.csv", index=False, encoding="utf-8-sig")


# =========================
# MAIN
# =========================
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CORPUS_ROOT.exists():
        raise FileNotFoundError(f"Corpus path does not exist: {CORPUS_ROOT}")
    if not DLUT_XLSX.exists():
        raise FileNotFoundError(f"DLUT file does not exist: {DLUT_XLSX}")

    print("Loading DLUT...")
    dlut_df, ambiguous_df = load_dlut_dictionary(DLUT_XLSX)
    add_words_to_jieba(dlut_df)
    dlut_lookup = build_dlut_lookup(dlut_df)

    print(f"DLUT words kept for analysis: {len(dlut_lookup):,}")
    print(f"DLUT words excluded as ambiguous (different main emotions): {len(ambiguous_df):,}")

    ambiguous_df.to_csv(OUTPUT_DIR / "dlut_ambiguous_excluded.csv", index=False, encoding="utf-8-sig")

    print("Preparing SQLite database...")
    conn = get_connection(DB_PATH)
    try:
        init_database(conn)
        if RESET_DB_ON_EACH_RUN:
            reset_database(conn)
            init_database(conn)

        print("Saving DLUT to database...")
        insert_dlut_words(conn, dlut_df)

        print("Processing corpus and writing into SQLite...")
        process_corpus(conn, CORPUS_ROOT, dlut_lookup, OUTPUT_DIR)

        print("Exporting CSV tables...")
        export_tables(conn, OUTPUT_DIR)

        print("Exporting contextual analysis for section 2.5...")
        export_context_analysis(
            conn=conn,
            output_dir=OUTPUT_DIR,
            target_words=CONTEXT_TARGET_WORDS,
        )
    finally:
        conn.close()

    print("Done.")
    print(f"Database: {DB_PATH}")
    print(f"CSV results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()