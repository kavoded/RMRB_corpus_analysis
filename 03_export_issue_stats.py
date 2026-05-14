import sqlite3
import pandas as pd

db_path = r"D:\HSE_new\Paper_course\Paper_2026\Analysis\emotion_analysis.db"
conn = sqlite3.connect(db_path)

issue_stats = pd.read_sql_query("""
SELECT
    date,
    COUNT(*) AS articles_in_issue,
    SUM(total_tokens) AS total_tokens,
    SUM(emotion_tokens) AS emotion_tokens,
    ROUND(SUM(emotion_tokens) * 1000.0 / SUM(total_tokens), 4) AS emotion_per_1000
FROM documents
GROUP BY date
ORDER BY date
""", conn)

print(issue_stats.to_string(index=False))

print("\n=== СВОДКА ПО ВЫПУСКАМ ===")
print(issue_stats[["articles_in_issue", "total_tokens", "emotion_tokens", "emotion_per_1000"]].describe())

issue_stats.to_csv("issue_stats.csv", index=False, encoding="utf-8-sig")

conn.close()
print("\nГотово: issue_stats.csv сохранён.")