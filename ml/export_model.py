"""
Empaqueta el modelo ganador como artefacto versionado (I1-I3):

    python -m ml.export_model --tag rf --version 1.0.0 --dataset-version expert-labels-v1
    -> artifacts/prioritization-v1.0.0.joblib + .sha256 + MODEL_CARD.json

Con --upload sube el artefacto al bucket privado de modelos (mismo esquema que
el NLP): s3://<bucket>/models/prioritization/v<version>/prioritization.joblib
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

from .common import MODELS, REPORTS, ROOT, bundle, sha256_file, save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--out", default=str(ROOT / "artifacts"))
    parser.add_argument("--upload", metavar="BUCKET")
    args = parser.parse_args()

    model = joblib.load(MODELS / f"{args.tag}.joblib")
    report = json.loads((REPORTS / f"{args.tag}.json").read_text())
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": args.dataset_version,
        "dataset_sha256": report["dataset_sha256"],
        "train_size": report["train_size"],
        "test_size": report["test_size"],
        "macro_f1": report["macro_f1"],
        "balanced_accuracy": report["balanced_accuracy"],
        "best_params": report["best_params"],
        "test_set": report.get("test_set"),
        "labels_are_expert": bool(report.get("labels_are_expert")),
    }
    artifact = bundle(model, algorithm=report["algorithm"], model_version=args.version, metadata=metadata)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"prioritization-v{args.version}.joblib"
    joblib.dump(artifact, path, compress=3)
    digest = sha256_file(path)
    (out_dir / f"prioritization-v{args.version}.sha256").write_text(digest + "\n")
    card = {"model_version": args.version, "algorithm": report["algorithm"], "feature_schema": artifact["feature_schema_version"],
            "features": list(artifact["feature_names"]), "classes": artifact["classes"], "artifact_sha256": digest,
            "artifact_bytes": path.stat().st_size, **metadata,
            "per_class_f1": {k: round(v["f1-score"], 4) for k, v in report["per_class"].items() if isinstance(v, dict) and "f1-score" in v}}
    save_json(card, out_dir / f"prioritization-v{args.version}.MODEL_CARD.json")
    print(f"{path} ({path.stat().st_size} bytes) sha256={digest}")

    if args.upload:
        import boto3

        key = f"models/prioritization/v{args.version}/prioritization.joblib"
        boto3.client("s3").upload_file(str(path), args.upload, key, ExtraArgs={"Metadata": {"sha256": digest}})
        boto3.client("s3").put_object(Bucket=args.upload, Key=key.replace(".joblib", ".MODEL_CARD.json"),
                                      Body=json.dumps(card, indent=2).encode(), ContentType="application/json")
        print(f"subido a s3://{args.upload}/{key}")


if __name__ == "__main__":
    main()
