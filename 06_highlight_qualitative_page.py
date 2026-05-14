import sqlite3
import html
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(r"D:\HSE_new\Paper_course\Paper_2026")

# Папка, внутри которой лежит структура:
# 2024/2024-07/20240719/20240719-02-01.txt
CORPUS_ROOT = Path(r"D:\Prog\Pycharm\Corpus\raw\Raw_2020-2025")

DATE = "2024-07-19"
PAGE_NO = 2


def find_database(project_root: Path) -> Path:
    candidates = list(project_root.rglob("emotion_analysis.db"))
    if not candidates:
        raise FileNotFoundError("emotion_analysis.db не найден")

    # Берём самый свежий файл базы
    return max(candidates, key=lambda p: p.stat().st_mtime)


def polarity_class(polarity: int) -> str:
    if polarity == 1:
        return "pos"
    if polarity == 2:
        return "neg"
    if polarity == 0:
        return "neu"
    if polarity == 3:
        return "mix"
    return "unk"


def highlight_text(text: str, hits_df: pd.DataFrame) -> str:
    """
    Подсвечивает в тексте слова, реально найденные в emotion_hits.
    Если одно слово встречается много раз, подсвечиваются все его вхождения
    в пределах этой статьи.
    """
    escaped_text = html.escape(text)

    word_info = {}

    for _, row in hits_df.iterrows():
        word = str(row["word"]).strip()
        if not word:
            continue

        if word not in word_info:
            polarity = int(row["polarity"])
            word_info[word] = {
                "emotion": row["emotion"],
                "polarity": polarity,
                "intensity": row["intensity"],
                "css": polarity_class(polarity),
            }

    if not word_info:
        return escaped_text

    # Сначала длинные слова, потом короткие, чтобы длинные единицы не разбивались
    words = sorted(word_info.keys(), key=len, reverse=True)

    pattern = re.compile("|".join(re.escape(html.escape(w)) for w in words))

    def replace(match: re.Match) -> str:
        escaped_word = match.group(0)
        raw_word = html.unescape(escaped_word)
        info = word_info.get(raw_word)

        if info is None:
            return escaped_word

        title = (
            f"{raw_word} | "
            f"категория: {info['emotion']} | "
            f"полярность: {info['polarity']} | "
            f"интенсивность: {info['intensity']}"
        )

        return (
            f'<span class="{info["css"]}" '
            f'title="{html.escape(title)}">{escaped_word}</span>'
        )

    return pattern.sub(replace, escaped_text)


db_path = find_database(PROJECT_ROOT)
print(f"Используется база: {db_path}")

conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)

query_hits = """
SELECT
    d.date,
    d.page_no,
    d.article_no,
    d.relative_path,
    h.token AS word,
    h.emotion,
    h.polarity,
    h.intensity
FROM emotion_hits h
JOIN documents d ON d.doc_id = h.doc_id
WHERE d.date = ?
  AND d.page_no = ?
ORDER BY d.article_no, h.hit_id;
"""

hits_df = pd.read_sql_query(query_hits, conn, params=(DATE, PAGE_NO))

query_docs = """
SELECT
    d.date,
    d.page_no,
    d.article_no,
    d.relative_path,
    d.total_tokens,
    d.emotion_tokens,
    d.emotion_per_1000
FROM documents d
WHERE d.date = ?
  AND d.page_no = ?
ORDER BY d.article_no;
"""

docs_df = pd.read_sql_query(query_docs, conn, params=(DATE, PAGE_NO))

conn.close()

print("Статьи на полосе:")
print(docs_df.to_string(index=False))

print("\nКоличество найденных эмоциональных слов по статьям:")
if hits_df.empty:
    print("Нет совпадений")
else:
    print(hits_df["article_no"].value_counts().sort_index())

html_sections = []

for _, doc in docs_df.iterrows():
    article_no = int(doc["article_no"])
    relative_path = doc["relative_path"]
    file_path = CORPUS_ROOT / relative_path

    article_hits = hits_df[hits_df["article_no"] == article_no]

    if not file_path.exists():
        section = f"""
        <section>
            <h2>Статья {article_no}</h2>
            <p class="path">{html.escape(relative_path)}</p>
            <p class="error">Файл не найден: {html.escape(str(file_path))}</p>
        </section>
        """
        html_sections.append(section)
        continue

    text = file_path.read_text(encoding="utf-8", errors="ignore")
    highlighted_text = highlight_text(text, article_hits)

    section = f"""
    <section>
        <h2>Статья {article_no}</h2>
        <p class="path">{html.escape(relative_path)}</p>
        <p>
            <b>Токенов:</b> {int(doc["total_tokens"])}; 
            <b>эмоциональных совпадений:</b> {int(doc["emotion_tokens"])}; 
            <b>на 1000 токенов:</b> {doc["emotion_per_1000"]:.4f}
        </p>
        <pre>{highlighted_text}</pre>
    </section>
    """

    html_sections.append(section)


out_html = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Эмоциональная разметка — {DATE}, полоса {PAGE_NO}</title>
<style>
body {{
    font-family: "Times New Roman", SimSun, serif;
    margin: 40px;
    line-height: 1.6;
}}
h1, h2 {{
    font-family: "Times New Roman", SimSun, serif;
}}
pre {{
    white-space: pre-wrap;
    font-size: 16px;
    line-height: 1.8;
    border: 1px solid #ccc;
    padding: 16px;
}}
.path {{
    color: #666;
    font-size: 14px;
}}
.legend span {{
    display: inline-block;
    padding: 2px 8px;
    margin-right: 8px;
    border: 1px solid #999;
}}
.pos {{
    background: #fff59d;
}}
.neg {{
    background: #ffcdd2;
}}
.neu {{
    background: #bbdefb;
}}
.mix {{
    background: #e1bee7;
}}
.unk {{
    background: #eeeeee;
}}
.error {{
    color: #b00020;
}}
</style>
</head>
<body>

<h1>Эмоционально маркированная лексика на полосе № {PAGE_NO}</h1>

<p><b>Дата выпуска:</b> {DATE}</p>
<p><b>Всего найдено совпадений DLUT:</b> {len(hits_df)}</p>

<p class="legend">
<span class="pos">положительная полярнimport html
import re
import sqlite3
from pathlib import Path

import pandas as pd


# =========================
# USER SETTINGS
# =========================
# The corpus remains in the old location, but all generated results are written
# to Analysis_parallel_run, so the old Analysis folder is not modified.
CORPUS_ROOT = Path(r"D:\Prog\Pycharm\Corpus\raw\Raw_2020-2025")
DB_PATH = Path(r"D:\HSE_new\Paper_course\Paper_2026\Analysis_parallel_run\emotion_analysis.db")
OUTPUT_DIR = Path(r"D:\HSE_new\Paper_course\Paper_2026\Analysis_parallel_run\qualitative_highlight")

DATE = "2024-07-19"
PAGE_NO = 2


def get_connection(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database not found: {db_path}\n"
            "Run 01_build_database.py first, or check DB_PATH in this script."
        )
    return sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)


def polarity_class(polarity: int) -> str:
    if polarity == 1:
        return "pos"
    if polarity == 2:
        return "neg"
    if polarity == 0:
        return "neu"
    if polarity == 3:
        return "mix"
    return "unk"


def read_text_with_fallback(path: Path) -> str:
    for enc in ["utf-8", "utf-8-sig", "gb18030", "gbk"]:
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def highlight_text(text: str, hits_df: pd.DataFrame) -> str:
    """
    Highlights words detected in emotion_hits.
    This is intended as a qualitative visual illustration, not as a token-perfect annotation layer.
    """
    escaped_text = html.escape(text)
    word_info = {}

    for _, row in hits_df.iterrows():
        word = str(row["word"]).strip()
        if not word:
            continue
        if word not in word_info:
            polarity = int(row["polarity"])
            word_info[word] = {
                "emotion": row["emotion"],
                "polarity": polarity,
                "intensity": row["intensity"],
                "css": polarity_class(polarity),
            }

    if not word_info:
        return escaped_text

    words = sorted(word_info.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(html.escape(w)) for w in words))

    def replace(match: re.Match) -> str:
        escaped_word = match.group(0)
        raw_word = html.unescape(escaped_word)
        info = word_info.get(raw_word)
        if info is None:
            return escaped_word

        title = (
            f"{raw_word} | category: {info['emotion']} | "
            f"polarity: {info['polarity']} | intensity: {info['intensity']}"
        )
        return f'<span class="{info["css"]}" title="{html.escape(title)}">{escaped_word}</span>'

    return pattern.sub(replace, escaped_text)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Using database: {DB_PATH}")
    conn = get_connection(DB_PATH)
    try:
        hits_df = pd.read_sql_query(
            """
            SELECT
                d.date,
                d.page_no,
                d.article_no,
                d.relative_path,
                h.token AS word,
                h.emotion,
                h.polarity,
                h.intensity
            FROM emotion_hits h
            JOIN documents d ON d.doc_id = h.doc_id
            WHERE d.date = ?
              AND d.page_no = ?
            ORDER BY d.article_no, h.hit_id
            """,
            conn,
            params=(DATE, PAGE_NO),
        )

        docs_df = pd.read_sql_query(
            """
            SELECT
                d.date,
                d.page_no,
                d.article_no,
                d.relative_path,
                d.total_tokens,
                d.emotion_tokens,
                d.emotion_per_1000
            FROM documents d
            WHERE d.date = ?
              AND d.page_no = ?
            ORDER BY d.article_no
            """,
            conn,
            params=(DATE, PAGE_NO),
        )
    finally:
        conn.close()

    if docs_df.empty:
        raise ValueError(f"No documents found for DATE={DATE}, PAGE_NO={PAGE_NO}")

    print("Articles on selected page:")
    print(docs_df.to_string(index=False))

    html_sections = []
    for _, doc in docs_df.iterrows():
        article_no = int(doc["article_no"])
        relative_path = str(doc["relative_path"])
        file_path = CORPUS_ROOT / relative_path
        article_hits = hits_df[hits_df["article_no"] == article_no]

        if not file_path.exists():
            section = f"""
            <section>
                <h2>Article {article_no}</h2>
                <p class="path">{html.escape(relative_path)}</p>
                <p class="error">File not found: {html.escape(str(file_path))}</p>
            </section>
            """
            html_sections.append(section)
            continue

        text = read_text_with_fallback(file_path)
        highlighted_text = highlight_text(text, article_hits)

        section = f"""
        <section>
            <h2>Article {article_no}</h2>
            <p class="path">{html.escape(relative_path)}</p>
            <p>
                <b>Tokens:</b> {int(doc["total_tokens"])};
                <b>emotion hits:</b> {int(doc["emotion_tokens"])};
                <b>per 1000 tokens:</b> {float(doc["emotion_per_1000"]):.4f}
            </p>
            <pre>{highlighted_text}</pre>
        </section>
        """
        html_sections.append(section)

    out_html = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Emotion markup - {DATE}, page {PAGE_NO}</title>
<style>
body {{
    font-family: "Times New Roman", SimSun, serif;
    margin: 40px;
    line-height: 1.6;
}}
h1, h2 {{
    font-family: "Times New Roman", SimSun, serif;
}}
pre {{
    white-space: pre-wrap;
    font-size: 16px;
    line-height: 1.8;
    border: 1px solid #ccc;
    padding: 16px;
}}
.path {{ color: #666; font-size: 14px; }}
.legend span {{ display: inline-block; padding: 2px 8px; margin-right: 8px; border: 1px solid #999; }}
.pos {{ background: #fff59d; }}
.neg {{ background: #ffcdd2; }}
.neu {{ background: #bbdefb; }}
.mix {{ background: #e1bee7; }}
.unk {{ background: #eeeeee; }}
.error {{ color: #b00020; }}
</style>
</head>
<body>
<h1>Emotionally marked vocabulary on page {PAGE_NO}</h1>
<p><b>Issue date:</b> {DATE}</p>
<p><b>Total DLUT hits on this page:</b> {len(hits_df)}</p>
<p class="legend">
<span class="pos">positive polarity</span>
<span class="neg">negative polarity</span>
<span class="neu">neutral polarity</span>
<span class="mix">mixed polarity</span>
</p>
{''.join(html_sections)}
</body>
</html>
"""

    out_path = OUTPUT_DIR / f"highlighted_page_{DATE}_page_{PAGE_NO}.html"
    out_path.write_text(out_html, encoding="utf-8")
    print(f"\nDone: {out_path.resolve()}")


if __name__ == "__main__":
    main()
ость</span>
<span class="neg">отрицательная полярность</span>
<span class="neu">нейтральная полярность</span>
<span class="mix">смешанная полярность</span>
</p>

{''.join(html_sections)}

</body>
</html>
"""

out_path = Path(f"highlighted_page_{DATE}_page_{PAGE_NO}.html")
out_path.write_text(out_html, encoding="utf-8")

print(f"\nГотово: {out_path.resolve()}")
