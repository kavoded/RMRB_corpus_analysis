import sqlite3
import pandas as pd

db_path = r"D:\HSE_new\Paper_course\Paper_2026\Analysis\emotion_analysis.db"
conn = sqlite3.connect(db_path)

# 1. Общая сводка по корпусу
summary = pd.read_sql_query("""
SELECT
    COUNT(*) AS total_documents,
    SUM(total_tokens) AS total_tokens,
    SUM(emotion_tokens) AS total_emotion_tokens,
    ROUND(SUM(emotion_tokens) * 1000.0 / SUM(total_tokens), 4) AS overall_emotion_per_1000
FROM documents
""", conn)

# 2. Сколько текстов содержат эмоциональную лексику + min/max/avg плотности
distribution = pd.read_sql_query("""
SELECT
    COUNT(*) AS docs_with_emotion
FROM documents
WHERE emotion_tokens > 0
""", conn)

density_stats = pd.read_sql_query("""
SELECT
    ROUND(MIN(emotion_per_1000), 4) AS min_emotion_per_1000,
    ROUND(MAX(emotion_per_1000), 4) AS max_emotion_per_1000,
    ROUND(AVG(emotion_per_1000), 4) AS avg_emotion_per_1000
FROM documents
""", conn)

# 3. Сколько разных эмоциональных лексем встретилось в корпусе
unique_lexemes = pd.read_sql_query("""
SELECT COUNT(DISTINCT token) AS unique_emotion_lexemes
FROM emotion_hits
""", conn)

# 4. Топ слов по всему корпусу
top_words = pd.read_sql_query("""
SELECT
    h.token AS word,
    h.emotion,
    h.polarity,
    COUNT(*) AS count,
    ROUND(AVG(h.intensity), 4) AS avg_intensity
FROM emotion_hits h
GROUP BY h.token, h.emotion, h.polarity
ORDER BY count DESC, h.token
LIMIT 20
""", conn)

# 5. Эмоциональные категории по всему корпусу
emotion_overall = pd.read_sql_query("""
SELECT
    h.emotion,
    COUNT(*) AS count
FROM emotion_hits h
GROUP BY h.emotion
ORDER BY count DESC, h.emotion
""", conn)
emotion_overall["percent_of_emotion_hits"] = (
    emotion_overall["count"] / emotion_overall["count"].sum() * 100
).round(2)

# 6. Полярность по всему корпусу
polarity_overall = pd.read_sql_query("""
SELECT
    h.polarity,
    COUNT(*) AS count
FROM emotion_hits h
GROUP BY h.polarity
ORDER BY count DESC, h.polarity
""", conn)

polarity_map = {
    0: "Нейтральная",
    1: "Положительная",
    2: "Отрицательная",
    3: "Сочетающая положительную и отрицательную оценку",
}
polarity_overall["polarity_label"] = polarity_overall["polarity"].map(polarity_map).fillna(
    polarity_overall["polarity"].astype(str)
)
polarity_overall["percent_of_emotion_hits"] = (
    polarity_overall["count"] / polarity_overall["count"].sum() * 100
).round(2)

print("=== 1. ОБЩАЯ СВОДКА ===")
print(summary.to_string(index=False))
print()

print("=== 2. РАСПРЕДЕЛЕНИЕ ПО ТЕКСТАМ ===")
print(distribution.to_string(index=False))
print(density_stats.to_string(index=False))
print()

print("=== 3. РАЗНЫЕ ЭМОЦИОНАЛЬНЫЕ ЛЕКСЕМЫ ===")
print(unique_lexemes.to_string(index=False))
print()

print("=== 4. ТОП-20 СЛОВ ПО ВСЕМУ КОРПУСУ ===")
print(top_words.to_string(index=False))
print()

print("=== 5. ЭМОЦИОНАЛЬНЫЕ КАТЕГОРИИ ПО ВСЕМУ КОРПУСУ ===")
print(emotion_overall.to_string(index=False))
print()

print("=== 6. ПОЛЯРНОСТЬ ПО ВСЕМУ КОРПУСУ ===")
print(polarity_overall[["polarity_label", "count", "percent_of_emotion_hits"]].to_string(index=False))
print()

# Заодно сохраним в CSV
summary.to_csv("summary_23.csv", index=False, encoding="utf-8-sig")
distribution.to_csv("docs_with_emotion_23.csv", index=False, encoding="utf-8-sig")
density_stats.to_csv("density_stats_23.csv", index=False, encoding="utf-8-sig")
unique_lexemes.to_csv("unique_lexemes_23.csv", index=False, encoding="utf-8-sig")
top_words.to_csv("top_words_overall_23.csv", index=False, encoding="utf-8-sig")
emotion_overall.to_csv("emotion_overall_23.csv", index=False, encoding="utf-8-sig")
polarity_overall.to_csv("polarity_overall_23.csv", index=False, encoding="utf-8-sig")

conn.close()
print("Готово: CSV-файлы сохранены рядом со скриптом.")