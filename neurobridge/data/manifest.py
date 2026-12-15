"""Dataset discovery: walks a directory and builds a manifest of subjects/sessions/files."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RecordingFile:
    path: Path
    subject_id: str
    session_id: str
    file_format: str  # "gdf" | "edf" | "npy" | "mat" | "fif"


@dataclass
class SubjectRecord:
    subject_id: str
    recordings: list[RecordingFile] = field(default_factory=list)

    @property
    def n_sessions(self) -> int:
        return len({r.session_id for r in self.recordings})

    @property
    def n_files(self) -> int:
        return len(self.recordings)


@dataclass
class DataManifest:
    root: Path
    subjects: dict[str, SubjectRecord] = field(default_factory=dict)

    @property
    def subject_ids(self) -> list[str]:
        return sorted(self.subjects.keys())

    @property
    def n_subjects(self) -> int:
        return len(self.subjects)

    def get_subject(self, subject_id: str) -> SubjectRecord:
        return self.subjects[subject_id]


_SUPPORTED_EXTENSIONS = {".gdf", ".edf", ".npy", ".mat", ".fif", ".cnt"}

# Heuristics for common EEG dataset naming conventions.
# These patterns are dataset-specific; the manifest builder falls back to
# using directory names as subject/session IDs if none match.
_SUBJECT_PREFIXES = ("sub-", "subject", "S", "A")
_SESSION_PREFIXES = ("ses-", "session", "run", "T")


def _infer_subject_session(
    rel_parts: list[str], filename: str
) -> tuple[str, str]:
    """Best-effort extraction of subject and session IDs from a relative path."""
    subject_id = "unknown"
    session_id = "S001"

    for part in rel_parts:
        low = part.lower()
        for pfx in _SUBJECT_PREFIXES:
            if low.startswith(pfx.lower()):
                subject_id = part
                break

    for part in rel_parts:
        low = part.lower()
        for pfx in _SESSION_PREFIXES:
            if low.startswith(pfx.lower()):
                session_id = part
                break

    if subject_id == "unknown" and rel_parts:
        subject_id = rel_parts[0]
    if session_id == "S001" and len(rel_parts) > 1:
        session_id = rel_parts[1]

    return subject_id, session_id


def build_manifest(root: str | Path) -> DataManifest:
    """Walk *root* and return a DataManifest of all EEG recording files found.

    Does not load any data; only records paths and inferred metadata.
    """
    root = Path(root)
    manifest = DataManifest(root=root)

    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in sorted(filenames):
            ext = Path(filename).suffix.lower()
            if ext not in _SUPPORTED_EXTENSIONS:
                continue

            full_path = Path(dirpath) / filename
            rel_parts = full_path.relative_to(root).parts[:-1]  # dirs only
            subject_id, session_id = _infer_subject_session(
                list(rel_parts), filename
            )

            rec = RecordingFile(
                path=full_path,
                subject_id=subject_id,
                session_id=session_id,
                file_format=ext.lstrip("."),
            )

            if subject_id not in manifest.subjects:
                manifest.subjects[subject_id] = SubjectRecord(
                    subject_id=subject_id
                )
            manifest.subjects[subject_id].recordings.append(rec)

    return manifest


def summarize_manifest(manifest: DataManifest) -> str:
    """Return a human-readable one-page summary of the manifest."""
    lines = [
        f"Dataset root : {manifest.root}",
        f"Subjects     : {manifest.n_subjects}",
    ]
    total_files = sum(s.n_files for s in manifest.subjects.values())
    lines.append(f"Total files  : {total_files}")

    formats: dict[str, int] = {}
    for subject in manifest.subjects.values():
        for rec in subject.recordings:
            formats[rec.file_format] = formats.get(rec.file_format, 0) + 1
    lines.append(f"Formats      : {formats}")

    per_subject_sessions = [
        s.n_sessions for s in manifest.subjects.values()
    ]
    if per_subject_sessions:
        lines.append(
            f"Sessions/subject: min={min(per_subject_sessions)}"
            f" max={max(per_subject_sessions)}"
            f" mean={sum(per_subject_sessions)/len(per_subject_sessions):.1f}"
        )

    return "\n".join(lines)
