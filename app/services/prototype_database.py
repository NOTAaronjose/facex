"""Local prototype database for Streamlit enrollment and recognition.

This module persists Phase 1 prototype labels and embeddings in a local SQLite
file so a user can enroll someone and then recognise them in a later video run.
It is intentionally scoped to the prototype interface; the production storage
target remains PostgreSQL with pgvector.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from app.core.recognition.identity_matcher import InMemoryEmbeddingStore
from app.domain.embeddings import EmbeddingRecord
from app.domain.enrollment import EnrollmentResult
from app.utils.time import utc_now


@dataclass(frozen=True)
class PrototypePerson:
    """A labeled person in the local prototype database."""

    person_id: str
    display_name: str
    consent_reference: str
    created_at: str
    active_embedding_count: int


class PrototypeFaceDatabase:
    """SQLite-backed local prototype store for labels and embeddings."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def initialize(self) -> None:
        """Create database tables when they do not exist."""

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS people (
                    person_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    consent_reference TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    active_embedding_count INTEGER NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    removed_at TEXT
                )
                """
            )
            self._ensure_column(connection, "people", "is_active", "INTEGER NOT NULL DEFAULT 1")
            self._ensure_column(connection, "people", "removed_at", "TEXT")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    embedding_id TEXT PRIMARY KEY,
                    person_id TEXT NOT NULL,
                    embedding_vector BLOB NOT NULL,
                    embedding_dimension INTEGER NOT NULL,
                    model_family TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    backbone TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    checkpoint_identifier TEXT NOT NULL,
                    checkpoint_hash TEXT NOT NULL,
                    preprocessing_version TEXT NOT NULL,
                    alignment_version TEXT NOT NULL,
                    quality_score REAL NOT NULL,
                    feature_norm REAL NOT NULL,
                    source_reference TEXT,
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL,
                    is_centroid INTEGER NOT NULL,
                    FOREIGN KEY(person_id) REFERENCES people(person_id)
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_embeddings_person ON embeddings(person_id)"
            )

    def list_people(self) -> list[PrototypePerson]:
        """Return enrolled people without exposing embeddings."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT person_id, display_name, consent_reference, created_at,
                       active_embedding_count
                FROM people
                WHERE is_active = 1
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [
            PrototypePerson(
                person_id=str(row["person_id"]),
                display_name=str(row["display_name"]),
                consent_reference=str(row["consent_reference"]),
                created_at=str(row["created_at"]),
                active_embedding_count=int(row["active_embedding_count"]),
            )
            for row in rows
        ]

    def load_embedding_store(self) -> InMemoryEmbeddingStore:
        """Load active embeddings into the Phase 1 matcher store."""

        store = InMemoryEmbeddingStore()
        with self._connect() as connection:
            people = connection.execute(
                "SELECT person_id, display_name FROM people WHERE is_active = 1"
            ).fetchall()
            store.display_names = {
                str(row["person_id"]): str(row["display_name"]) for row in people
            }
            rows = connection.execute(
                """
                SELECT *
                FROM embeddings
                WHERE is_active = 1
                  AND person_id IN (SELECT person_id FROM people WHERE is_active = 1)
                ORDER BY is_centroid DESC, created_at ASC
                """
            ).fetchall()
        for row in rows:
            dimension = int(row["embedding_dimension"])
            vector = np.frombuffer(row["embedding_vector"], dtype=np.float32).copy()
            if vector.shape != (dimension,):
                continue
            store.records.append(
                EmbeddingRecord(
                    embedding_id=str(row["embedding_id"]),
                    person_id=str(row["person_id"]),
                    embedding_vector=vector,
                    embedding_dimension=dimension,
                    model_family=str(row["model_family"]),
                    model_name=str(row["model_name"]),
                    backbone=str(row["backbone"]),
                    model_version=str(row["model_version"]),
                    checkpoint_identifier=str(row["checkpoint_identifier"]),
                    checkpoint_hash=str(row["checkpoint_hash"]),
                    preprocessing_version=str(row["preprocessing_version"]),
                    alignment_version=str(row["alignment_version"]),
                    quality_score=float(row["quality_score"]),
                    feature_norm=float(row["feature_norm"]),
                    source_reference=row["source_reference"],
                    created_at=_parse_iso_datetime(str(row["created_at"])),
                    is_active=bool(row["is_active"]),
                    is_centroid=bool(row["is_centroid"]),
                )
            )
        return store

    def save_enrollment(
        self,
        result: EnrollmentResult,
        display_name: str,
        consent_reference: str,
        records: list[EmbeddingRecord],
    ) -> None:
        """Persist the labeled person and their active embeddings."""

        if not result.person_id:
            raise ValueError("result.person_id is required")
        matching_records = [record for record in records if record.person_id == result.person_id]
        created_at = (result.completed_at or utc_now()).isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO people (
                    person_id, display_name, consent_reference, created_at,
                    active_embedding_count, is_active, removed_at
                )
                VALUES (?, ?, ?, ?, ?, 1, NULL)
                ON CONFLICT(person_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    consent_reference = excluded.consent_reference,
                    active_embedding_count = excluded.active_embedding_count,
                    is_active = 1,
                    removed_at = NULL
                """,
                (
                    result.person_id,
                    display_name,
                    consent_reference,
                    created_at,
                    len(matching_records),
                ),
            )
            for record in matching_records:
                self._save_embedding(connection, record)

    def remove_person(self, person_id: str) -> bool:
        """Deactivate a person and all embeddings in the local prototype store."""

        removed_at = utc_now().isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE people
                SET is_active = 0,
                    active_embedding_count = 0,
                    removed_at = ?
                WHERE person_id = ?
                  AND is_active = 1
                """,
                (removed_at, person_id),
            )
            connection.execute(
                """
                UPDATE embeddings
                SET is_active = 0
                WHERE person_id = ?
                """,
                (person_id,),
            )
            return cursor.rowcount > 0

    def _save_embedding(self, connection: sqlite3.Connection, record: EmbeddingRecord) -> None:
        if record.embedding_vector is None:
            return
        vector = np.asarray(record.embedding_vector, dtype=np.float32)
        created_at = (record.created_at or utc_now()).isoformat()
        connection.execute(
            """
            INSERT INTO embeddings (
                embedding_id, person_id, embedding_vector, embedding_dimension,
                model_family, model_name, backbone, model_version,
                checkpoint_identifier, checkpoint_hash, preprocessing_version,
                alignment_version, quality_score, feature_norm, source_reference,
                created_at, is_active, is_centroid
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(embedding_id) DO UPDATE SET
                person_id = excluded.person_id,
                embedding_vector = excluded.embedding_vector,
                quality_score = excluded.quality_score,
                feature_norm = excluded.feature_norm,
                is_active = excluded.is_active,
                is_centroid = excluded.is_centroid
            """,
            (
                record.embedding_id,
                record.person_id,
                vector.tobytes(),
                record.embedding_dimension,
                record.model_family,
                record.model_name,
                record.backbone,
                record.model_version,
                record.checkpoint_identifier,
                record.checkpoint_hash,
                record.preprocessing_version,
                record.alignment_version,
                record.quality_score,
                record.feature_norm,
                record.source_reference,
                created_at,
                int(record.is_active),
                int(record.is_centroid),
            ),
        )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _ensure_column(
        connection: sqlite3.Connection,
        table_name: str,
        column_name: str,
        column_definition: str,
    ) -> None:
        columns = {
            str(row["name"])
            for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()
        }
        if column_name not in columns:
            connection.execute(
                f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_definition}"
            )


def _parse_iso_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value)
