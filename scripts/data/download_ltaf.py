#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Download helper for PhysioNet LTAF data.

Milestone 1 implementation:
- Optionally download records via AWS S3 (physionet-open bucket, no-sign-request)
- Validate required WFDB files per record
- Emit deterministic validation manifest
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_DB_DIR = "ltafdb/1.0.0"
DEFAULT_S3_BUCKET = "physionet-open"


def _normalize_record_id(record_id: str) -> str:
    rid = record_id.strip().replace("\\", "/")
    for ext in (".hea", ".dat", ".atr"):
        if rid.endswith(ext):
            rid = rid[: -len(ext)]
    return rid


def _discover_local_records(target_dir: Path) -> list[str]:
    if not target_dir.exists():
        return []
    records = {
        _normalize_record_id(str(path.relative_to(target_dir).with_suffix("")))
        for path in target_dir.rglob("*.hea")
    }
    return sorted([r for r in records if r])


def _load_records_file(target_dir: Path) -> list[str]:
    records_file = target_dir / "RECORDS"
    if not records_file.exists():
        return []
    lines = [line.strip() for line in records_file.read_text(encoding="utf-8").splitlines()]
    return sorted({_normalize_record_id(line) for line in lines if line})


def _resolve_records(target_dir: Path, records_arg: list[str] | None) -> list[str]:
    if records_arg:
        return sorted({_normalize_record_id(r) for r in records_arg if r.strip()})

    records_file_list = _load_records_file(target_dir)
    if records_file_list:
        return records_file_list

    return _discover_local_records(target_dir)


def _validate_records(
    target_dir: Path,
    records: list[str],
    require_annotations: bool,
) -> dict[str, object]:
    required_exts = ["hea", "dat", "atr"] if require_annotations else ["hea", "dat"]
    details: list[dict[str, object]] = []

    for record_id in records:
        base = target_dir / record_id
        missing = [ext for ext in required_exts if not base.with_suffix(f".{ext}").exists()]
        details.append(
            {
                "record_id": record_id,
                "ok": len(missing) == 0,
                "missing": missing,
            }
        )

    missing_records = [d["record_id"] for d in details if not d["ok"]]
    return {
        "required_exts": required_exts,
        "n_records": len(records),
        "n_ok": len(records) - len(missing_records),
        "n_missing": len(missing_records),
        "missing_records": missing_records,
        "details": details,
    }


def _write_manifest(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and validate LTAF raw WFDB files for LTAF-Haystack generation.",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path("data/ltafdb/raw"),
        help="Directory where raw LTAF WFDB files are stored/downloaded.",
    )
    parser.add_argument(
        "--records",
        nargs="*",
        default=None,
        help="Optional subset of record IDs to validate/download.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download records from the PhysioNet S3 mirror before validation.",
    )
    parser.add_argument(
        "--db-dir",
        default=DEFAULT_DB_DIR,
        help="Database prefix under the S3 bucket (default: ltafdb/1.0.0).",
    )
    parser.add_argument(
        "--s3-bucket",
        default=DEFAULT_S3_BUCKET,
        help="S3 bucket hosting the PhysioNet mirror (default: physionet-open).",
    )
    parser.add_argument(
        "--require-annotations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require .atr annotation files during validation (default: true).",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help="Optional output path for validation manifest JSON.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any required files are missing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print actions and expected checks without downloading/writing files.",
    )
    args = parser.parse_args()

    target_dir = args.target_dir
    manifest_path = args.manifest_path or (target_dir / "download_manifest.json")

    target_dir.mkdir(parents=True, exist_ok=True)

    if args.download and not args.dry_run:
        if shutil.which("aws") is None:
            raise SystemExit(
                "The 'aws' CLI is required for S3 download. Install it via "
                "`brew install awscli` or see https://aws.amazon.com/cli/."
            )

        s3_uri = f"s3://{args.s3_bucket}/{args.db_dir.strip('/')}/"
        sync_cmd = [
            "aws",
            "s3",
            "sync",
            "--no-sign-request",
            s3_uri,
            str(target_dir),
        ]

        if args.records:
            sync_cmd.append("--exclude")
            sync_cmd.append("*")
            for record_id in args.records:
                rid = record_id.strip().replace("\\", "/")
                if not rid:
                    continue
                for ext in ("hea", "dat", "atr"):
                    sync_cmd.append("--include")
                    sync_cmd.append(f"{rid}.{ext}")

        print(f"Running: {' '.join(sync_cmd)}")
        subprocess.run(sync_cmd, check=True)

    records = _resolve_records(target_dir=target_dir, records_arg=args.records)
    report = _validate_records(
        target_dir=target_dir,
        records=records,
        require_annotations=args.require_annotations,
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_dir": str(target_dir),
        "db_dir": args.db_dir,
        "records_arg": args.records,
        "download_requested": bool(args.download),
        "require_annotations": bool(args.require_annotations),
        "validation": report,
    }

    if args.dry_run:
        print("[DRY RUN] LTAF download/validation plan")
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _write_manifest(manifest_path, payload)
        print(f"Validation manifest written to {manifest_path}")
        print(
            f"Validated {report['n_records']} records: "
            f"{report['n_ok']} complete, {report['n_missing']} missing"
        )

    if args.strict and report["n_missing"] > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
