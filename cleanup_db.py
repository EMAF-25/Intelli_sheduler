"""
Remove rows with old/invalid task type names from the history DB.
Keeps only rows matching the current 9 task type names.
"""
import sqlite3
from database.history_db import HistoryDB

VALID_TYPES = {
    "IoT Sensor",
    "Web Request",
    "Database Query",
    "Social Media Feed",
    "Batch ETL",
    "Image Recognition",
    "Video Encoding",
    "Big Data Analytics",
    "ML Model Training",
}

db = HistoryDB()
print(f"DB rows before cleanup: {db.count():,}")

conn = sqlite3.connect(db._path)
placeholders = ",".join("?" * len(VALID_TYPES))
cur = conn.execute(
    f"DELETE FROM executions WHERE task_type NOT IN ({placeholders})",
    list(VALID_TYPES)
)
deleted = cur.rowcount
conn.commit()
conn.close()

print(f"Deleted : {deleted:,} rows with old task type names")
print(f"DB rows after cleanup: {db.count():,}")

# Retrain regression predictor on clean data
from prediction.regression_predictor import RegressionPredictor
pred = RegressionPredictor(db)
ok = pred.fit()
if ok:
    pred.save()
    print("Regression predictor re-trained on clean data and saved.")
else:
    print("Not enough data yet - predictor will use heuristics until more data is collected.")
