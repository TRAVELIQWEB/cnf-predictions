import argparse
import json
import logging
import os
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from pymongo import MongoClient

from scripts.export_mongodb import (
    PROJECT_ROOT,
    SOURCE_ENV_FILE,
    export_collection,
    get_mongodb_uri,
)
from scripts.train_model import train


LOGGER = logging.getLogger("daily_retrain")


def _trigger_api_reload(reload_url: str, api_key: str) -> bool:
    req = urllib.request.Request(
        reload_url,
        method="POST",
        headers={"X-API-Key": api_key, "Content-Type": "application/json"},
        data=b"{}",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return 200 <= response.status < 300
    except Exception as error:
        LOGGER.warning("API reload call to %s did not succeed: %s", reload_url, error)
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Daily incremental export + rolling retrain + champion gate + zero-downtime hot reload."
        )
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=SOURCE_ENV_FILE,
        help="Env file containing MONGODB_URI and BOOKING_ID_HMAC_SECRET",
    )
    parser.add_argument(
        "--uri-env",
        default="MONGODB_URI",
        help="Environment variable holding the MongoDB URI",
    )
    parser.add_argument(
        "--database",
        default="irctc-prod",
        help="MongoDB database name (default: irctc-prod)",
    )
    parser.add_argument(
        "--collection",
        default="railpayrequests",
        help="MongoDB collection name (default: railpayrequests)",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "booking_history_prod_1m.csv",
        help="Master rolling training CSV path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "confirmation_model.joblib",
        help="Production model artifact path",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=3,
        help="Days of recently completed journeys to merge on each daily run (default: 3)",
    )
    parser.add_argument(
        "--rolling-days",
        type=int,
        default=540,
        help="Retain at most this many days of historical journeys in the master CSV (default: 540)",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Skip MongoDB export and retrain directly on --data",
    )
    parser.add_argument(
        "--api-reload-url",
        default="",
        help="Optional live API reload endpoint (e.g. http://127.0.0.1:8000/v1/model/reload)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if (PROJECT_ROOT / ".env").is_file():
        load_dotenv(PROJECT_ROOT / ".env", override=False)
    if args.env_file.is_file():
        load_dotenv(args.env_file, override=False)

    if not args.skip_export:
        uri = get_mongodb_uri(args.env_file, args.uri_env)
        secret = os.getenv("BOOKING_ID_HMAC_SECRET", "")
        if not uri:
            raise SystemExit(
                f"MongoDB URI not found in {args.uri_env}; set it or pass --skip-export."
            )
        if len(secret) < 32:
            raise SystemExit("BOOKING_ID_HMAC_SECRET must be at least 32 characters.")

        today_ist = datetime.now(ZoneInfo("Asia/Kolkata")).date()
        from_date = today_ist - timedelta(days=max(1, args.lookback_days))
        to_date = today_ist

        client = MongoClient(
            uri,
            appName="confirm-prob-daily-retrain",
            connectTimeoutMS=10000,
            serverSelectionTimeoutMS=10000,
            readPreference="secondaryPreferred",
        )
        try:
            client.admin.command("ping")
            collection = client[args.database][args.collection]
            summary = export_collection(
                collection,
                args.data,
                secret.encode("utf-8"),
                append=True,
                rolling_days=args.rolling_days,
                from_date=from_date,
                to_date=to_date,
            )
            LOGGER.info("Daily export merge summary (%s..%s): %s", from_date, to_date, summary)
        finally:
            client.close()

    metrics = train(
        args.data,
        args.output,
        champion_gate=True,
    )
    LOGGER.info("Daily retrain succeeded. Metrics: %s", json.dumps(metrics, sort_keys=True))

    if args.api_reload_url:
        api_key = os.getenv("API_KEY", "")
        reloaded = _trigger_api_reload(args.api_reload_url, api_key)
        LOGGER.info("Immediate API reload triggered: %s", reloaded)


if __name__ == "__main__":
    main()

