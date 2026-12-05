"""Package lightweight offline Colab H100/L4 bundle with SHA-256 manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import zipfile

FILES_TO_PACK: tuple[str, ...] = (
    "pyproject.toml",
    "src/vifinsql/__init__.py",
    "src/vifinsql/schema.py",
    "src/vifinsql/prompts.py",
    "src/vifinsql/verifier.py",
    "src/vifinsql/eval_harness.py",
    "data/vn_quant_primary.duckdb",
    "data/vn_quant_fuzz.duckdb",
    "data/warehouse_manifest.json",
    "data/eval_locked_100.jsonl",
    "data/train_seed_templates.json",
    "data/train_sft_v2.jsonl",
    "data/train_grpo_v2.jsonl",
    "data/v2_dataset_audit.json",
)


def pack_colab_bundle(project_root: pathlib.Path, out_zip: pathlib.Path) -> dict[str, object]:
    """Create deterministic zip bundle containing code, dual DuckDBs, and locked eval set."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()

    manifest_files: dict[str, dict[str, object]] = {}
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in FILES_TO_PACK:
            src = project_root / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing required bundle file: {src}")
            data = src.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            manifest_files[rel] = {"bytes": len(data), "sha256": sha}
            info = zipfile.ZipInfo(filename=rel, date_time=(2026, 12, 4, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)

        manifest = {"bundle_version": "vifinsql-colab-v2", "files": manifest_files}
        m_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        info = zipfile.ZipInfo(filename="bundle_manifest.json", date_time=(2026, 12, 4, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(info, m_bytes)

    zip_sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    return {
        "out_zip": str(out_zip),
        "zip_bytes": out_zip.stat().st_size,
        "zip_sha256": zip_sha,
        "file_count": len(manifest_files),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Package vifinsql_colab_bundle.zip")
    ap.add_argument("--project-root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument(
        "--out",
        default=str(pathlib.Path(__file__).resolve().parents[2] / "dist" / "vifinsql_colab_bundle.zip"),
    )
    args = ap.parse_args()
    summary = pack_colab_bundle(pathlib.Path(args.project_root), pathlib.Path(args.out))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
