"""Local upload history with one record per submission and shared video bytes."""
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import sqlite3
import json
import numpy as np
import pandas as pd
from tempfile import TemporaryDirectory


VIDEO_TYPES = ("mp4", "mov", "m4v", "avi", "mkv")


class VideoHistory:
    def __init__(self, directory):
        self.directory = Path(directory)

    def _connect(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.directory / "uploads.sqlite3")
        connection.row_factory = sqlite3.Row
        connection.execute(
            """CREATE TABLE IF NOT EXISTS uploads (
                id INTEGER PRIMARY KEY,
                submission TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                filename TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute("""CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY, submission TEXT NOT NULL, created_at TEXT NOT NULL,
            total REAL, payload TEXT NOT NULL, replay BLOB NOT NULL)""")
        connection.execute("""CREATE TABLE IF NOT EXISTS drafts (
            submission TEXT PRIMARY KEY, marks TEXT NOT NULL)""")
        return connection

    def draft(self, submission):
        with closing(self._connect()) as db:
            row = db.execute("SELECT marks FROM drafts WHERE submission=?", (submission,)).fetchone()
            return json.loads(row[0]) if row else None

    def save_draft(self, submission, marks):
        with closing(self._connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO drafts VALUES (?,?)",
                       (submission, json.dumps(marks, default=np.generic.item)))

    def versions(self, submission):
        with closing(self._connect()) as db:
            return db.execute("SELECT id, created_at, total FROM analyses WHERE submission=? ORDER BY id DESC",
                              (submission,)).fetchall()

    def archive(self, submission, marks, report):
        data, metrics, (fps, slots), clip = report
        payload = json.dumps(dict(marks=marks, metrics=metrics, fps=fps, slots=slots.tolist(),
                                  attrs=data.attrs, types=data.dtypes.astype(str).to_dict(),
                                  columns=data.astype(object).where(data.notna(), None).to_dict("list")),
                             default=np.generic.item, allow_nan=False)
        with closing(self._connect()) as db, db:
            db.execute("""INSERT INTO analyses (submission, created_at, total, payload, replay)
                          VALUES (?,?,?,?,?)""", (submission, datetime.now(timezone.utc).isoformat(),
                                                  data.attrs["score"]["total"], payload, clip))
            db.execute("DELETE FROM drafts WHERE submission=?", (submission,))

    def restore(self, submission, version):
        with closing(self._connect()) as db:
            row = db.execute("SELECT payload, replay FROM analyses WHERE submission=? AND id=?",
                             (submission, version)).fetchone()
        if not row:
            raise ValueError("分析记录不存在")
        obj = json.loads(row["payload"])
        data = pd.DataFrame(obj["columns"]).astype(obj["types"])
        data.attrs.update(obj["attrs"])
        return obj["marks"], (data, obj["metrics"], (obj["fps"], np.asarray(obj["slots"])), row["replay"])

    def save(self, submission, name, content):
        name = Path(name.replace("\\", "/")).name
        suffix = Path(name).suffix.lower()
        if suffix[1:] not in VIDEO_TYPES or not content:
            raise ValueError("请选择非空的视频文件。")
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT filename FROM uploads WHERE submission = ?", (submission,)).fetchone()
            if row is not None:
                return self.path_for(row)
            filename = sha256(content).hexdigest() + suffix
            destination = self.directory / filename
            if not destination.is_file():
                with TemporaryDirectory(prefix=".incoming-", dir=self.directory) as folder:
                    staged = Path(folder) / filename
                    staged.write_bytes(content)
                    staged.replace(destination)
            with connection:
                connection.execute(
                    "INSERT OR IGNORE INTO uploads (submission, name, filename, created_at) VALUES (?, ?, ?, ?)",
                    (submission, name, filename, datetime.now(timezone.utc).isoformat(timespec="seconds")),
                )
            return destination

    def entries(self):
        if not self.directory.is_dir():
            return []
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT id, submission, name, filename, created_at FROM uploads ORDER BY id DESC").fetchall()
        return [row for row in rows if self.path_for(row).is_file()]

    def path_for(self, entry):
        return self.directory / entry["filename"]
