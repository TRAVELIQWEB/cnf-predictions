# Rail Confirmation Probability API

Production-oriented FastAPI service for estimating whether **every passenger on a booking will be fully confirmed by chart preparation**. It uses the booking, route, class, quota, availability/status, and passenger-count fields found in `rail-apis/src/rail`; it does not call IRCTC or another railway service itself.

The estimate is not an official status or a booking guarantee. The API deliberately returns `503` until a model has been trained with real, labeled outcomes; it never substitutes a made-up probability.

## Rail data structure reviewed

- Booking requests contain `trainNo`, `fromStation`, `toStation`, `journeyDate`, `jclass`, `quota`, and `passengerList` (`initiaterailbooking/dto/booking-request.dto.ts`).
- Availability records contain train/route/class/quota fields and `avlDayList[]`, including `availablityDate`, `availablityStatus`, and `wlType` (`trainavailability/schemas/train-data.schema.ts` and `trainavailability/schemas/avl-day.schema.ts`).
- PNR status payloads are stored as a flexible raw payload (`integrations/integration-pnr-status.schema.ts`); the exact upstream passenger-status field names therefore need mapping after inspecting a real, redacted response.
- Passenger names, PNRs, phone numbers, emails, IDs, and payment details are not needed by this model and must not be sent to it or included in the training CSV.

## Run locally

Python 3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use the project-root `.env` file for both the API and existing local configuration. Keep existing MongoDB settings; add or update these API settings in that file:

```powershell
$apiKey = python -c "import secrets; print(secrets.token_hex(32))"
$envLines = if (Test-Path .env) { Get-Content .env } else { @() }
foreach ($name in @("APP_ENV", "API_KEY", "MODEL_PATH")) {
    $envLines = @($envLines | Where-Object { $_ -notmatch "^$name=" })
}
$envLines += "APP_ENV=development"
$envLines += "API_KEY=$apiKey"
$envLines += "MODEL_PATH=models/confirmation_model.joblib"
Set-Content -Path .env -Value $envLines -Encoding ascii
```

This preserves other `.env` settings and writes a new random API key without printing it. Start the API:

```powershell
uvicorn app.main:app --env-file .env --host 127.0.0.1 --port 8000
```

For tests and training-data validation, install the development dependencies with `python -m pip install -r requirements-dev.txt`.

`GET /health/live` checks that the process is running. `GET /health/ready` reports `503` until a model artifact and a strong API key are configured. API documentation is available at `/docs` in development.

## Prediction API

`POST /v1/predict` accepts the current status (for example `GNWL 12`, `RAC 3`, or `CNF`) and an observation timestamp with its timezone:

```json
{
  "train_no": "12345",
  "from_station": "NDLS",
  "to_station": "HWH",
  "travel_class": "3A",
  "quota": "GN",
  "current_status": "GNWL 12",
  "journey_date": "2026-12-10",
  "observed_at": "2026-11-04T10:00:00+05:30",
  "passenger_count": 2
}
```

Successful response:

```json
{
  "confirmation_probability": 0.73,
  "prediction_percentage": 73,
  "prediction": "73% Chance",
  "confirmation_band": "HIGH",
  "prediction_scope": "all passengers fully confirmed by chart preparation",
  "model_version": "hgb-20261105T045052Z",
  "prediction_generated_at": "2026-11-05T10:15:00+00:00",
  "disclaimer": "Estimate only; this is not an official railway status or guarantee."
}
```

- `prediction_percentage` is an integer `0`–`100` (`100` for open `AVAILABLE` / `CNF`, `0` for `REGRET`, and rounded percentage for Waitlist/RAC).
- `prediction` returns upstream-compatible display text: `"Available"`, `"Confirmed"`, `"No More Booking"` (for `REGRET`), `"<N>% Chance"` (`>= 30%`), or `"Low Chance"` (`< 30%`).
- `confirmation_band` maps `confirmation_probability` into UI-ready tiers: `VERY_HIGH` (`>= 0.85`), `HIGH` (`>= 0.65`), `MEDIUM` (`>= 0.35`), and `LOW` (`< 0.35`).

Map the API's snake_case fields from the rail service's camelCase fields. Use an actual current passenger/PNR status for `current_status`, not an availability value from a different date. Normalize the status into one current code and position (such as `GNWL 12`, `RAC 8`, or compound running statuses like `GNWL/18/WL 12` / `RAC 12/RAC 8`); quota aliases (`GENERAL` -> `GN`, `TATKAL` -> `TQ`, `LADIES` -> `LD`) are automatically canonicalized.

### One availability/status prediction

`POST /v1/predict/availability` accepts one observed availability or PNR status in `availability_status`, such as `AVL 5`, `AVAILABLE 250`, or `GNWL 12`. When open seats cover `passenger_count`, it returns the empirical confirmed probability (`~0.999+`); when open seats are fewer than `passenger_count` (partial availability), it estimates the confirmation chance for the spillover waitlisted passengers.

```json
{
  "train_no": "12345",
  "from_station": "NDLS",
  "to_station": "HWH",
  "travel_class": "3A",
  "quota": "GN",
  "availability_status": "AVL 5",
  "journey_date": "2026-11-10",
  "observed_at": "2026-11-04T10:00:00+05:30",
  "passenger_count": 1
}
```

### Bulk predictions

`POST /v1/predict/bulk` accepts 1–100 bookings per request. Each entry has the same fields as `/v1/predict`; the response returns results in the same order with a zero-based `index` for matching each result to its input. The batch is validated as a whole: if an entry is invalid, the API returns `422` and does not return partial results.

```json
{
  "predictions": [
    {
      "train_no": "12345",
      "from_station": "NDLS",
      "to_station": "HWH",
      "travel_class": "3A",
      "quota": "GN",
      "current_status": "GNWL 12",
      "journey_date": "2026-11-10",
      "observed_at": "2026-11-04T10:00:00+05:30",
      "passenger_count": 2
    },
    {
      "train_no": "12345",
      "from_station": "NDLS",
      "to_station": "HWH",
      "travel_class": "3A",
      "quota": "GN",
      "current_status": "RAC 3",
      "journey_date": "2026-11-10",
      "observed_at": "2026-11-04T10:00:00+05:30",
      "passenger_count": 1
    }
  ]
}
```

The bulk response contains `predictions`, where every result has `index`, `confirmation_probability`, `prediction_percentage`, `prediction`, `confirmation_band`, `prediction_scope`, `model_version`, `prediction_generated_at`, and `disclaimer`.

### Model metadata and zero-downtime hot reload

- `GET /v1/model/info` (requires `X-API-Key`) returns the active `model_version`, `trained_at`, `queue_position_learned`, and holdout `metrics`.
- `POST /v1/model/reload` (requires `X-API-Key`) immediately checks `MODEL_PATH` and swaps in a newly trained artifact without restarting `uvicorn`.
- Automatic background hot-reload also checks `MODEL_PATH` every `MODEL_RELOAD_INTERVAL_SECONDS` (default `30` seconds). If a reload ever fails validation, the active healthy model remains in service.

PowerShell test request from a second terminal (loads the same key without displaying it):

```powershell
$apiKey = ((Get-Content .env | Where-Object { $_ -like 'API_KEY=*' }) -replace '^API_KEY=', '')
$headers = @{ "X-API-Key" = $apiKey }
$body = @{
    train_no = "12345"
    from_station = "NDLS"
    to_station = "HWH"
    travel_class = "3A"
    quota = "GN"
    current_status = "GNWL 12"
    journey_date = "2026-11-10"
    observed_at = "2026-11-04T10:00:00+05:30"
    passenger_count = 2
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
    -Uri "http://127.0.0.1:8000/v1/predict" `
    -Headers $headers `
    -ContentType "application/json" `
    -Body $body
```

For real requests, replace the example route, journey date, and status with current railway data. `observed_at` must be the actual timezone-aware observation time. Do not send passenger names, PNRs, phone numbers, emails, or IDs. `confirmation_probability` is between 0 and 1 (multiply by 100 for percent); it estimates whether all passengers will be confirmed by chart preparation, not a railway guarantee.

### Production configuration

Set a long, secret `API_KEY` and `APP_ENV=production`; send it as the `X-API-Key` header. Readiness fails if a strong key or trained model is missing, and interactive API docs are disabled. Keep the model artifact and secrets out of source control. Serve behind TLS and a managed ingress/reverse proxy; add deployment-specific request rate limits, monitoring, and secret management.

```powershell
$env:API_KEY = "<secret from your secret manager>"
$env:APP_ENV = "production"
$env:MODEL_PATH = "models/confirmation_model.joblib"
$env:MODEL_RELOAD_INTERVAL_SECONDS = "30"
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2
```

For zero-downtime daily retraining in Docker, mount `models/` as a shared read-only volume for the API container so newly promoted `confirmation_model.joblib` files are picked up automatically.

## Training data needed

Use the header and format in `data/training_template.csv`. Collect historical snapshots from availability/PNR polling and their eventual **final PNR outcome after chart preparation**:

| Column | Meaning / source |
|---|---|
| `booking_group_id` | Stable, non-reversible pseudonymous booking identifier shared by all snapshots for one booking; do not use a raw PNR. |
| `train_no`, `from_station`, `to_station` | `trainNo`, `from`, `to` (or request `fromStation`, `toStation`). |
| `travel_class`, `quota` | `enqClass`/`jclass` and `quota`. |
| `current_status` | Status **at the snapshot time**, normalized to e.g. `GNWL 12`, `RLWL 5`, `RAC 3`, `CNF`. |
| `journey_date`, `observed_at` | Travel date and timezone-aware snapshot timestamp; use the actual observation time, not the data export time. |
| `passenger_count` | Number of passengers represented by this booking. |
| `outcome_confirmed` | `1` only if all passengers were fully confirmed by chart preparation; `0` for a final RAC/WL outcome. Exclude canceled bookings, unresolved outcomes, test bookings, and duplicates. |

Take multiple snapshots at realistic intervals (especially as chart preparation approaches), pair each with its final outcome, and retain the same pseudonymous group ID for every snapshot of one booking. Keep the label definition consistent. Include representative routes, seasons, classes, quotas, waitlist types/positions, and lead times. A minimum of 50 independent bookings is enforced to prevent accidental toy training; it is **not** enough to establish production accuracy. Aim for many thousands of completed, representative bookings and validate calibration and performance on later dates/routes before relying on estimates. Never train on fields collected after the snapshot or on the final status itself.

### Use a MongoDB Compass export without sharing production data

If you already exported the production collection in MongoDB Compass, do **not** export it again with a Python/MongoDB download command. An export in CSV format can flatten or lose the nested passenger/status arrays. Re-export the collection in Compass as **JSON** instead, and process that JSON locally on your computer. Do not upload a raw production dump: it can contain passenger names, PNRs, and other private information.

1. In MongoDB Compass, connect to the correct production cluster, open the correct database and `railpayrequests` collection, clear any filters, and make sure Documents shows records. Choose **Export Collection**, select **JSON**, and save to:

   ```text
   C:\Users\TEAM\FWMSPL\confirm-prob\data\railpayrequests.json
   ```

   If Compass offers a field selection, export `_id` and the `RBTktres`, `PnrStatus`, and `LastStatus` fields. Avoid sharing the raw JSON.

2. Make sure the project has its local `.env` with the same private `BOOKING_ID_HMAC_SECRET` used for ID pseudonymization, then convert the JSON locally:

   ```powershell
   cd C:\Users\TEAM\FWMSPL\confirm-prob
   python -m pip install -r requirements.txt -r requirements-dev.txt
   python -m scripts.convert_mongodb_export --input data\railpayrequests.json --output data\booking_history.csv --overwrite
   ```

   The converter extracts IRCTC waitlist/RAC queue numbers from `bookingStatusDetails`, `bookingBerthNo`, `bookingWlNo`, or inline status strings, maps `psgnwlType` (`GNWL`, `RLWL`, `PQWL`, `TQWL`), and selects the least-confirmed passenger per booking. Passenger names, PNRs, and IDs are never written to the CSV.

3. If `rows_exported` is greater than zero, train from the converted CSV:

   ```powershell
   python -m scripts.train_model --data data\booking_history.csv --output models\confirmation_model.joblib
   ```

### Download and export directly from MongoDB

1. In `C:\Users\TEAM\FWMSPL\confirm-prob`, create a private `.env` file:

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

   Replace `MONGODB_URI` with your production connection string and `BOOKING_ID_HMAC_SECRET` with the output of `python -c "import secrets; print(secrets.token_hex(32))"`. Keep this secret private and unchanged for future exports. Use a MongoDB account with **read-only** access to the booking collection.

2. Export historical production data:

   ```powershell
   python -m scripts.export_mongodb --env-file .env.production --database irctc-prod --collection railpayrequests --from-date 2024-11-04 --to-date 2026-11-04 --limit 1000000 --output data\booking_history_prod_1m.csv --overwrite
   python -m scripts.train_model --data data\booking_history_prod_1m.csv --output models\confirmation_model.joblib
   ```

### Automated daily incremental learning

To continuously merge newly chart-prepared bookings day-by-day, keep a rolling 540-day window, validate against a champion-vs-challenger Brier quality gate, and hot-reload the live API:

```powershell
python -m scripts.daily_retrain --env-file .env.production --database irctc-prod --data data\booking_history_prod_1m.csv --output models\confirmation_model.joblib --lookback-days 3 --rolling-days 540 --api-reload-url http://127.0.0.1:8000/v1/model/reload
```

Training uses `RailConfirmationPredictor`: already-confirmed (`CNF`) and open-seat (`AVAILABLE`) cases are separated from uncertain Waitlist/RAC bookings, while Waitlist/RAC outcomes are modeled with target-encoded route/train/class and destination-festival interactions (`app/holidays.py` + `holidays`, covering Diwali, Chhath Puja, Holi, Dussehra/Durga Puja, Eid, Raksha Bandhan, Ganesh Chaturthi, Sankranti/Pongal, Christmas/New Year, long weekends, and school vacation peaks automatically from `journey_date`), monotonic `HistGradientBoostingClassifier` constraints on queue depth, passenger count, and festival rush tier, and out-of-fold probability calibration. Both overall holdout metrics, `waitlist_rac_*` metrics, and `festival_waitlist_*` metrics are recorded in the model bundle. Only load model artifacts from a trusted training environment: `joblib` artifacts can execute code when loaded.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
pytest
```
# cnf-predictions
