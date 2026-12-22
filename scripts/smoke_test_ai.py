"""
Production Smoke-Test Suite for Self-Hosted Rail AI (`confirm-prob`).

Zero extra test dependencies required (works directly in production `.venv`).
Run anytime after editing NLU, memory, form parser, or conversation model:
    .venv/Scripts/python.exe scripts/smoke_test_ai.py
    (or on Linux VPS: .venv/bin/python scripts/smoke_test_ai.py)

Covers:
  1. SMS Shorthand + Fallback Train ("25/12 NDLS-MMCT 3A 12952 nahi mili to 12954")
  2. Story-Style Reversed Hindi + Senior Citizen Hint
  3. Multi-Date Auto-Hunter ("next week kisi bhi din")
  4. Round-Trip Auto-Split (`returnDate` without swapping onward route)
  5. GST Copy-Paste Extraction in Search Prompt (15-char GSTIN + State auto-map)
  6. Permanent User Memory: Save GST / Show Memory / Forget GST
  7. Active Booking Form: Apply Saved GST / Paste GST + Save / Clear GST / No Saved GST
  8. Layered Multi-Turn Context: State -> City follow-up
  9. Tatkal Live IST Countdown + Non-Rail Guard
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import create_app  # noqa: E402
from app.schemas import ChatDispatchRequest  # noqa: E402


async def _run_suite() -> int:
    passed = 0
    failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if condition:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            failed += 1
            print(f"  [FAIL] {name} -> {detail}")

    print("=== Rail AI Production Smoke-Test Suite ===")

    app = create_app()
    dispatch_route = next(
        r for r in app.routes if getattr(r, "path", None) == "/v1/chat/dispatch"
    )
    dispatch_fn = dispatch_route.endpoint
    fake_req = SimpleNamespace(app=app)

    async with app.router.lifespan_context(app):
        def run_dispatch(
            prompt: str,
            *,
            user_name: str = "Vikram",
            previous_context: dict[str, Any] | None = None,
            recent_turns: list[dict[str, Any]] | None = None,
            active_booking_context: dict[str, Any] | None = None,
            user_behavior: dict[str, Any] | None = None,
            session_state: dict[str, Any] | None = None,
            user_memory: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            user_ctx: dict[str, Any] = {}
            if user_behavior is not None:
                user_ctx["behavior"] = user_behavior
            if session_state is not None:
                user_ctx["sessionState"] = session_state
            if user_memory is not None:
                user_ctx["memoryFacts"] = user_memory
            payload = ChatDispatchRequest(
                prompt=prompt,
                userName=user_name,
                previousContext=previous_context,
                recentTurns=recent_turns or [],
                activeBookingContext=active_booking_context,
                userContext=user_ctx or None,
            )
            res = dispatch_fn(payload, fake_req)
            return res.model_dump()

        # 1. SMS Shorthand + Fallback Train
        r1 = run_dispatch("25/12 NDLS-MMCT 3A 12952 nahi mili to 12954")
        ps1 = r1.get("parsedSearch") or {}
        check(
            "1. SMS Shorthand + Fallback Train",
            (not r1["handled"])
            and ps1.get("fromStationCode") == "NDLS"
            and ps1.get("toStationCode") == "MMCT"
            and "3A" in (ps1.get("travelClasses") or [])
            and ps1.get("trainNumber") == "12952"
            and "12954" in (ps1.get("fallbackTrainNumbers") or [])
            and "12952" not in (ps1.get("excludeTrainNumbers") or []),
            f"handled={r1['handled']}, ps={ps1}",
        )

        # 2. Story-Style Reversed Hindi + Senior Citizen Hint
        r2 = run_dispatch(
            "Mummy 64 saal ki hain unko Jaipur jana hai Delhi se kal 3A me lower berth chahiye"
        )
        ps2 = r2.get("parsedSearch") or {}
        check(
            "2. Story-Style Reversed Hindi + Senior Hint",
            (not r2["handled"])
            and ps2.get("fromStationCode") in ("NDLS", "DLI", "DEC")
            and ps2.get("toStationCode") == "JP"
            and isinstance(ps2.get("seniorStoryHint"), dict)
            and bool(ps2["seniorStoryHint"].get("isSenior")),
            f"handled={r2['handled']}, ps={ps2}",
        )

        # 3. Multi-Date Auto-Hunter
        r3 = run_dispatch("Delhi se Jaipur next week kisi bhi din 3A confirm")
        ps3 = r3.get("parsedSearch") or {}
        check(
            "3. Multi-Date Auto-Hunter",
            (not r3["handled"])
            and ps3.get("dateMode") in ("FLEXIBLE_RANGE", "FLEXIBLE_MULTI")
            and len(ps3.get("candidateDates") or []) >= 4,
            f"handled={r3['handled']}, dateMode={ps3.get('dateMode')}, dates={ps3.get('candidateDates')}",
        )

        # 4. Round-Trip Auto-Split (must NOT swap onward route!)
        r4 = run_dispatch("Delhi se Jaipur 25 Dec aur wapsi 28 Dec 3A")
        ps4 = r4.get("parsedSearch") or {}
        check(
            "4. Round-Trip Auto-Split (`returnDate` + Onward Intact)",
            (not r4["handled"])
            and ps4.get("fromStationCode") in ("NDLS", "DLI")
            and ps4.get("toStationCode") == "JP"
            and str(ps4.get("journeyDate") or "").endswith("-12-25")
            and str(ps4.get("returnDate") or "").endswith("-12-28"),
            f"from={ps4.get('fromStationCode')}, to={ps4.get('toStationCode')}, date={ps4.get('journeyDate')}, returnDate={ps4.get('returnDate')}",
        )

        # 5. GST Copy-Paste Extraction in Search Prompt
        r5 = run_dispatch(
            "Delhi se Mumbai kal 3A\nGSTIN: 07AABCU9603R1ZM\nCompany: Sharma Travels Pvt Ltd\nConnaught Place, New Delhi 110001"
        )
        ps5 = r5.get("parsedSearch") or {}
        gst5 = ps5.get("gstDetails")
        check(
            "5. GST Copy-Paste Extraction in Search Prompt",
            (not r5["handled"])
            and ps5.get("fromStationCode") in ("NDLS", "DLI")
            and ps5.get("toStationCode") in ("MMCT", "CSMT", "BDTS", "BCT")
            and isinstance(gst5, dict)
            and gst5.get("gstNumber") == "07AABCU9603R1ZM"
            and gst5.get("state") == "DELHI"
            and gst5.get("pincode") == "110001",
            f"handled={r5['handled']}, gst={gst5}",
        )

        # 6a. Save GST to Permanent Memory
        r6a = run_dispatch(
            "Mera GST yaad rakhna 27AADCB2230M1Z2 Apex Infra Solutions Pvt Ltd Andheri East Mumbai 400069"
        )
        mem6a = r6a.get("memoryUpdates") or {}
        saved_gst = mem6a.get("savedGst")
        check(
            "6a. Permanent Memory — Save GST",
            r6a["handled"]
            and r6a["intent"] == "MEMORY_SAVE"
            and isinstance(saved_gst, dict)
            and saved_gst.get("gstNumber") == "27AADCB2230M1Z2"
            and saved_gst.get("state") == "MAHARASHTRA"
            and saved_gst.get("pincode") == "400069",
            f"handled={r6a['handled']}, intent={r6a['intent']}, mem={mem6a}",
        )

        # 6b. Show Memory includes Saved GST
        r6b = run_dispatch(
            "Meri memory dikhao",
            user_memory={"defaultFood": "VEG", "defaultBerth": "LB", "savedGst": saved_gst},
        )
        check(
            "6b. Permanent Memory — Show Saved GST",
            r6b["handled"]
            and r6b["intent"] == "MEMORY_SHOW"
            and "27AADCB2230M1Z2" in (r6b.get("reply") or ""),
            f"intent={r6b['intent']}, reply={r6b.get('reply')}",
        )

        # 6c. Forget GST from Memory
        r6c = run_dispatch(
            "Mera GST bhool jao",
            user_memory={"savedGst": saved_gst},
        )
        check(
            "6c. Permanent Memory — Forget GST",
            r6c["handled"]
            and r6c["intent"] == "MEMORY_FORGET"
            and (r6c.get("memoryUpdates") or {}).get("forgetField") == "gst",
            f"intent={r6c['intent']}, mem={r6c.get('memoryUpdates')}",
        )

        # 7a. Active Booking Form — Apply Saved GST
        active_form = {
            "trainNumber": "12952",
            "trainName": "MUMBAI RAJDHANI",
            "travelClass": "3A",
            "quota": "GN",
            "fromStation": "NDLS",
            "toStation": "MMCT",
            "boardingStation": "NDLS",
            "mobile": "9876543210",
            "passengers": [{"name": "Rohit Sharma", "age": 32, "gender": "M", "berthPreference": "LB"}],
        }
        r7a = run_dispatch(
            "mera gst laga do",
            active_booking_context=active_form,
            user_memory={"savedGst": saved_gst},
        )
        act7a = r7a.get("bookingFormAction") or {}
        check(
            "7a. Booking Form — Apply Saved GST",
            r7a["handled"]
            and act7a.get("type") == "UPDATE_FORM"
            and (act7a.get("gstData") or {}).get("gstNumber") == "27AADCB2230M1Z2",
            f"handled={r7a['handled']}, action={act7a}",
        )

        # 7b. Active Booking Form — Paste GST + Remember
        r7b = run_dispatch(
            "GST 07AABCU9603R1ZM Sharma Travels Delhi 110001 yaad rakhna",
            active_booking_context=active_form,
        )
        act7b = r7b.get("bookingFormAction") or {}
        check(
            "7b. Booking Form — Paste GST + Save To Memory",
            r7b["handled"]
            and act7b.get("type") == "UPDATE_FORM"
            and (act7b.get("gstData") or {}).get("gstNumber") == "07AABCU9603R1ZM"
            and bool(act7b.get("saveGstToMemory")),
            f"handled={r7b['handled']}, action={act7b}",
        )

        # 7c. Active Booking Form — Clear GST
        r7c = run_dispatch(
            "gst hata do",
            active_booking_context=active_form,
        )
        act7c = r7c.get("bookingFormAction") or {}
        check(
            "7c. Booking Form — Remove/Clear GST",
            r7c["handled"] and act7c.get("type") == "UPDATE_FORM" and act7c.get("clearGst") is True,
            f"handled={r7c['handled']}, action={act7c}",
        )

        # 7d. Active Booking Form — No Saved GST Graceful Help
        r7d = run_dispatch(
            "saved gst laga do",
            active_booking_context=active_form,
            user_memory={},
        )
        act7d = r7d.get("bookingFormAction") or {}
        check(
            "7d. Booking Form — No Saved GST Helpful Reply",
            r7d["handled"]
            and r7d["intent"] == "BOOKING_FORM_EDIT_HELP"
            and "gst" in (r7d.get("reply") or "").lower(),
            f"handled={r7d['handled']}, intent={r7d['intent']}, reply={r7d.get('reply')}",
        )

        # 8. Layered State -> City Follow-Up Continuity
        r8a = run_dispatch("Delhi se Gujarat jana hai kal")
        r8b = run_dispatch(
            "Ahmedabad",
            session_state=r8a.get("stateUpdates"),
        )
        ps8b = r8b.get("parsedSearch") or {}
        check(
            "8. Layered Continuity — State Clarification -> City Search",
            r8a["handled"]
            and (not r8b["handled"])
            and ps8b.get("fromStationCode") in ("NDLS", "DLI")
            and ps8b.get("toStationCode") == "ADI",
            f"step1_handled={r8a['handled']}, step2_handled={r8b['handled']}, ps2={ps8b}",
        )

        # 9. Tatkal Countdown + Non-Rail Guard
        r9a = run_dispatch("Tatkal khulne me kitna time bacha hai?")
        r9b = run_dispatch("can u convert time ist to indian time zone")
        check(
            "9a. Tatkal Live IST Countdown",
            r9a["handled"] and "tatkal" in (r9a.get("reply") or "").lower(),
            f"handled={r9a['handled']}, intent={r9a['intent']}",
        )
        check(
            "9b. Non-Rail Guard (No Bogus TIM->CAN Train Search)",
            r9b["handled"] and r9b.get("parsedSearch") is None,
            f"handled={r9b['handled']}, intent={r9b['intent']}",
        )

    total = passed + failed
    print(f"\nSUMMARY: {passed}/{total} PASSED, {failed} FAILED")
    return 0 if failed == 0 else 1


def main() -> int:
    return asyncio.run(_run_suite())


if __name__ == "__main__":
    raise SystemExit(main())
