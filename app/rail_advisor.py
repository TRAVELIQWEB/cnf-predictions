"""Live-Data Rail Decision & Advisory Engine (Level 1.5).

Uses real IRCTC trains, fares, timings, ML confirmation probabilities, confirmed
2-PNR splits, and passenger ages from `search_context` to give grounded,
human-friendly travel agent recommendations with ZERO hallucination (~2-5 ms).
"""
from __future__ import annotations

import re
from typing import Any


def _parse_hhmm_minutes(hhmm: str | None) -> int | None:
    if not hhmm:
        return None
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", str(hhmm))
    if not m:
        return None
    hh, mm = int(m.group(1)), int(m.group(2))
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return hh * 60 + mm
    return None


def _is_odd_night_hour(hhmm: str | None) -> bool:
    mins = _parse_hhmm_minutes(hhmm)
    if mins is None:
        return False
    # 00:30 to 04:45 AM arrivals/departures are uncomfortable for families/seniors
    return 30 <= mins <= 285


def _safe_fare(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        num = float(val)
        return num if num > 0 else None
    except (TypeError, ValueError):
        return None


def _fmt_fare(val: Any) -> str:
    f = _safe_fare(val)
    return f"₹{int(round(f)):,}" if f is not None else ""


def _pick_best_class(train: dict[str, Any], prefer_ac: bool = False) -> dict[str, Any] | None:
    classes = train.get("classAvailability") or []
    if not isinstance(classes, list) or not classes:
        return None

    cat_rank = {"AVAILABLE": 0, "RAC": 1, "WL": 2, "NO_DATA": 3, "REGRET": 4, "NOT_AVAILABLE": 5}
    ac_set = {"3A", "2A", "3E", "1A", "CC", "EC"}

    def _key(c: dict[str, Any]) -> tuple[int, int, int, float]:
        cat = str(c.get("category") or "NO_DATA").upper()
        cls = str(c.get("travelClass") or "").upper()
        pct = c.get("confirmationPercentage")
        pct_score = -(int(pct) if isinstance(pct, (int, float)) else (100 if cat == "AVAILABLE" else 0))
        ac_pref = 0 if (prefer_ac and cls in ac_set) else (1 if prefer_ac else 0)
        fare = _safe_fare(c.get("fare")) or 999999.0
        return (cat_rank.get(cat, 6), ac_pref, pct_score, fare)

    return min(classes, key=_key)


def _train_decision_score(
    train: dict[str, Any],
    *,
    family_mode: bool = False,
) -> tuple[float, dict[str, Any] | None]:
    best_cls = _pick_best_class(train, prefer_ac=family_mode)
    score = 0.0
    if best_cls:
        cat = str(best_cls.get("category") or "NO_DATA").upper()
        pct = best_cls.get("confirmationPercentage")
        if cat == "AVAILABLE":
            score += 120.0
        elif cat == "RAC":
            score += 75.0 + (float(pct) * 0.25 if isinstance(pct, (int, float)) else 15.0)
        elif cat == "WL":
            score += 20.0 + (float(pct) * 0.5 if isinstance(pct, (int, float)) else 0.0)
        cls_code = str(best_cls.get("travelClass") or "").upper()
        if family_mode and cls_code in {"3A", "2A", "1A", "CC"}:
            score += 18.0
        elif family_mode and cls_code == "3E":
            score += 8.0
        fare = _safe_fare(best_cls.get("fare"))
        if fare:
            score -= min(18.0, fare / 350.0)

    dur = train.get("durationMinutes")
    if isinstance(dur, (int, float)) and dur > 0:
        score -= min(28.0, float(dur) / 60.0)

    dep = train.get("departureTime")
    arr = train.get("arrivalTime")
    if family_mode:
        if _is_odd_night_hour(arr):
            score -= 26.0
        if _is_odd_night_hour(dep):
            score -= 18.0
        arr_m = _parse_hhmm_minutes(arr)
        if arr_m is not None and 360 <= arr_m <= 1320:  # 06:00 - 22:00 arrival
            score += 14.0
    else:
        if _is_odd_night_hour(arr):
            score -= 6.0

    return score, best_cls


def _describe_class_status(cls_obj: dict[str, Any] | None) -> str:
    if not cls_obj:
        return "Live check pending"
    cls = str(cls_obj.get("travelClass") or "").upper()
    st = str(cls_obj.get("status") or "Tap to check")
    cat = str(cls_obj.get("category") or "NO_DATA").upper()
    pct = cls_obj.get("confirmationPercentage")
    fare_s = _fmt_fare(cls_obj.get("fare"))
    parts = [f"{cls}: {st}"]
    if fare_s:
        parts.append(fare_s)
    if cat in {"RAC", "WL"} and isinstance(pct, (int, float)) and pct > 0:
        parts.append(f"~{int(round(pct))}% chance")
    return " · ".join(parts)


def _format_booking_offer(
    train: dict[str, Any],
    cls_obj: dict[str, Any] | None,
    lang: str,
) -> tuple[str, str, str | None]:
    t_no = str(train.get("trainNumber") or "")
    t_cls = str((cls_obj or {}).get("travelClass") or "").upper() or None
    cls_label = f" ({t_cls})" if t_cls else ""
    if lang == "en":
        offer = f'\n\nWant me to open the booking form for **{t_no}{cls_label}**? Just reply **"yes"**!'
    else:
        offer = f'\n\nKaho to **{t_no}{cls_label}** ka booking form khol du? Bas **"haan"** likh dein!'
    return offer, t_no, t_cls


def advise_compare_trains(
    prompt: str,
    ctx: dict[str, Any] | None,
    lang: str,
    name_suffix: str,
) -> dict[str, Any]:
    trains = (ctx or {}).get("trains") or []
    if not trains or len(trains) < 2:
        if len(trains) == 1:
            t0 = trains[0]
            c0 = _pick_best_class(t0)
            offer, rec_no, rec_cls = _format_booking_offer(t0, c0, lang)
            reply = (
                f"Is route par abhi 1 main train dikh rahi hai{name_suffix}: **{t0.get('trainNumber')} {t0.get('trainName')}** "
                f"({t0.get('departureTime')} → {t0.get('arrivalTime')}, {t0.get('duration')}h · {_describe_class_status(c0)}).{offer}"
                if lang != "en"
                else f"There's 1 main train in your current results{name_suffix}: **{t0.get('trainNumber')} {t0.get('trainName')}** "
                f"({t0.get('departureTime')} → {t0.get('arrivalTime')}, {t0.get('duration')}h · {_describe_class_status(c0)}).{offer}"
            )
            return {
                "reply": reply,
                "quickSuggestions": ["Haan book krdo", "Agla din check karo"],
                "recommendedTrainNumber": rec_no,
                "recommendedClass": rec_cls,
            }
        reply = (
            f"Pehle apna route search kar lein{name_suffix} (jaise `Delhi se Mumbai kal 3A`), phir main top trains ko timing, fare aur confirm chance par side-by-side compare karke best train bata dunga!"
            if lang != "en"
            else f"Search your route first{name_suffix} (e.g. `Delhi to Mumbai tomorrow 3A`), and I'll compare the top trains on timing, fare, and confirmation probability!"
        )
        return {
            "reply": reply,
            "quickSuggestions": ["Delhi se Mumbai kal 3A", "Delhi se Jodhpur kal SL 3A"],
            "recommendedTrainNumber": None,
            "recommendedClass": None,
        }

    mentioned_nums = re.findall(r"\b(\d{5})\b", prompt)
    picked: list[dict[str, Any]] = []
    for num in mentioned_nums:
        match = next((t for t in trains if str(t.get("trainNumber")) == num), None)
        if match and match not in picked:
            picked.append(match)
        if len(picked) == 2:
            break

    if len(picked) < 2:
        scored_all = sorted(
            trains,
            key=lambda tr: _train_decision_score(tr)[0],
            reverse=True,
        )
        for tr in scored_all:
            if tr not in picked:
                picked.append(tr)
            if len(picked) == 2:
                break

    t1, t2 = picked[0], picked[1]
    s1, c1 = _train_decision_score(t1)
    s2, c2 = _train_decision_score(t2)
    winner, winner_cls = (t1, c1) if s1 >= s2 else (t2, c2)
    loser = t2 if winner is t1 else t1

    reasons: list[str] = []
    w_cat = str((winner_cls or {}).get("category") or "")
    l_cls = c2 if winner is t1 else c1
    l_cat = str((l_cls or {}).get("category") or "")
    if w_cat == "AVAILABLE" and l_cat != "AVAILABLE":
        reasons.append("confirmed seat available hai" if lang != "en" else "it has confirmed seats")
    w_dur = winner.get("durationMinutes") or 99999
    l_dur = loser.get("durationMinutes") or 99999
    if w_dur < l_dur - 15:
        diff_min = int(l_dur - w_dur)
        hrs, mins = divmod(diff_min, 60)
        diff_txt = f"{hrs}h {mins}m" if hrs else f"{mins}m"
        reasons.append(f"{diff_txt} zyada tez hai" if lang != "en" else f"{diff_txt} faster")
    w_fare = _safe_fare((winner_cls or {}).get("fare"))
    l_fare = _safe_fare((l_cls or {}).get("fare"))
    if w_fare and l_fare and w_fare < l_fare:
        reasons.append(f"₹{int(round(l_fare - w_fare))} sasti hai" if lang != "en" else f"₹{int(round(l_fare - w_fare))} cheaper")
    if not reasons:
        reasons.append("overall timing aur confirm chance balance sabse best hai" if lang != "en" else "best overall balance of timing and confirmation chance")

    offer, rec_no, rec_cls = _format_booking_offer(winner, winner_cls, lang)
    reason_str = " aur ".join(reasons) if lang != "en" else " and ".join(reasons)
    if lang == "en":
        reply = (
            f"Here's a quick comparison{name_suffix}:\n"
            f"1. **{t1.get('trainNumber')} {t1.get('trainName')}**: {t1.get('departureTime')} → {t1.get('arrivalTime')} ({t1.get('duration')}h) · {_describe_class_status(c1)}\n"
            f"2. **{t2.get('trainNumber')} {t2.get('trainName')}**: {t2.get('departureTime')} → {t2.get('arrivalTime')} ({t2.get('duration')}h) · {_describe_class_status(c2)}\n\n"
            f"**My Verdict:** Go with **{winner.get('trainNumber')} {winner.get('trainName')}** — {reason_str}.{offer}"
        )
    else:
        reply = (
            f"Dono trains ka seedha comparison{name_suffix}:\n"
            f"1. **{t1.get('trainNumber')} {t1.get('trainName')}**: {t1.get('departureTime')} → {t1.get('arrivalTime')} ({t1.get('duration')}h) · {_describe_class_status(c1)}\n"
            f"2. **{t2.get('trainNumber')} {t2.get('trainName')}**: {t2.get('departureTime')} → {t2.get('arrivalTime')} ({t2.get('duration')}h) · {_describe_class_status(c2)}\n\n"
            f"**Mera Verdict:** **{winner.get('trainNumber')} {winner.get('trainName')}** better rahegi — kyunki ye {reason_str}.{offer}"
        )

    return {
        "reply": reply,
        "quickSuggestions": ["Haan book krdo", "Family ke liye kaunsi best hai?", "RAC lu ya split?"],
        "recommendedTrainNumber": rec_no,
        "recommendedClass": rec_cls,
    }


def advise_rac_wl_vs_split(
    prompt: str,
    ctx: dict[str, Any] | None,
    lang: str,
    name_suffix: str,
) -> dict[str, Any]:
    trains = (ctx or {}).get("trains") or []
    splits = (ctx or {}).get("confirmedSplits") or []

    if trains:
        scored = sorted(trains, key=lambda tr: _train_decision_score(tr)[0], reverse=True)
        top_train = scored[0]
        top_cls = _pick_best_class(top_train)
        cat = str((top_cls or {}).get("category") or "NO_DATA").upper()
        pct = (top_cls or {}).get("confirmationPercentage")
        pct_num = int(round(pct)) if isinstance(pct, (int, float)) else None

        if cat == "AVAILABLE":
            offer, rec_no, rec_cls = _format_booking_offer(top_train, top_cls, lang)
            reply = (
                f"Good news{name_suffix}! Direct confirmed seat already available hai — **{top_train.get('trainNumber')} {top_train.get('trainName')}** ({_describe_class_status(top_cls)}). Split ya Tatkal ki zaroorat hi nahi hai!{offer}"
                if lang != "en"
                else f"Great news{name_suffix}! Direct confirmed seats are already available on **{top_train.get('trainNumber')} {top_train.get('trainName')}** ({_describe_class_status(top_cls)}) — no need for split or Tatkal!{offer}"
            )
            return {
                "reply": reply,
                "quickSuggestions": ["Haan book krdo", "Sabse sasti train konsi hai?"],
                "recommendedTrainNumber": rec_no,
                "recommendedClass": rec_cls,
            }

        if cat == "RAC" or (pct_num is not None and pct_num >= 75):
            offer, rec_no, rec_cls = _format_booking_offer(top_train, top_cls, lang)
            split_extra = ""
            if splits:
                sp = splits[0]
                split_extra = (
                    f" (Waise **Confirmed 2-PNR Split** via **{sp.get('hubStation')}** bhi ready hai agar 100% abhi confirm berth chahiye.)"
                    if lang != "en"
                    else f" (A confirmed **2-PNR Split** via **{sp.get('hubStation')}** is also ready if you want guaranteed berths right away.)"
                )
            reply = (
                f"Meri salaah{name_suffix}: **Direct 1-PNR hi lena smart rahega!** **{top_train.get('trainNumber')} {top_train.get('trainName')}** ({_describe_class_status(top_cls)}) me confirm hone ka strong chance hai — RAC me boarding guaranteed hoti hai aur beech me seat/train change ka jhanjhat nahi hota.{split_extra}{offer}"
                if lang != "en"
                else f"My advice{name_suffix}: **Stick with Direct 1-PNR!** **{top_train.get('trainNumber')} {top_train.get('trainName')}** ({_describe_class_status(top_cls)}) has a strong confirmation chance and saves you the hassle of changing seats.{split_extra}{offer}"
            )
            return {
                "reply": reply,
                "quickSuggestions": ["Haan book krdo", "Split dikhao", "Agla din check karo"],
                "recommendedTrainNumber": rec_no,
                "recommendedClass": rec_cls,
            }

        if splits:
            sp = splits[0]
            fare_s = _fmt_fare(sp.get("totalFare"))
            same_txt = "Same Train (sirf seat change)" if sp.get("isSameTrain") else "Connecting Trains"
            reply = (
                f"Direct **{top_train.get('trainNumber')}** ({_describe_class_status(top_cls)}) par confirm hone ka risk zyada hai{name_suffix}.\n"
                f"**Mera Decision:** **Confirmed 2-PNR Split via {sp.get('hubStation')}** lena bahut safe rahega — **{sp.get('leg1Train')} → {sp.get('leg2Train')}** ({same_txt}{f', total {fare_s}' if fare_s else ''}), dono PNRs 100% confirmed hain!\n\n"
                f"PNR 1 book karne ke liye **`split pnr 1 book krdo`** likhein ya neeche **Split / 2-PNR** tab kholein."
                if lang != "en"
                else f"Direct **{top_train.get('trainNumber')}** ({_describe_class_status(top_cls)}) carries higher waitlist risk{name_suffix}.\n"
                f"**My Decision:** Go with the **Confirmed 2-PNR Split via {sp.get('hubStation')}** ({sp.get('leg1Train')} → {sp.get('leg2Train')}{f', total {fare_s}' if fare_s else ''}) — both legs are 100% confirmed!\n\n"
                f"Say **`book split pnr 1`** to open PNR 1 booking right away."
            )
            return {
                "reply": reply,
                "quickSuggestions": ["Split PNR 1 book krdo", "Split dikhao", "Agla din check karo"],
                "recommendedTrainNumber": None,
                "recommendedClass": None,
            }

        reply = (
            f"Abhi direct **{top_train.get('trainNumber')}** ({_describe_class_status(top_cls)}) par confirmation chance kam hai aur is date par confirmed 2-PNR split bhi available nahi hai{name_suffix}.\n"
            "**Smart Options:**\n"
            "1. **6-Day Ribbon** me green (confirmed) date switch karein.\n"
            "2. **3E / 3A / 2A** jaisi adjacent class check karein (kai baar SL WL hoti hai par 3E/3A confirmed mil jati hai).\n"
            "3. Journey se 1 din pehle **Agent Tatkal** try karein (**10:30 AM AC / 11:30 AM SL**)."
            if lang != "en"
            else f"Direct **{top_train.get('trainNumber')}** ({_describe_class_status(top_cls)}) has low confirmation odds and no confirmed 2-PNR split is open on this date{name_suffix}.\n"
            "**Smart Options:** Check a green date on the **6-Day Ribbon**, try **3E/3A/2A** classes, or book **Agent Tatkal** 1 day prior (**10:30 AM AC / 11:30 AM SL**)."
        )
        return {
            "reply": reply,
            "quickSuggestions": ["Agla din check karo", "3A me dekho", "Tatkal me dekho"],
            "recommendedTrainNumber": None,
            "recommendedClass": None,
        }

    # General rule-of-thumb when no route searched yet
    reply = (
        f"Simple decision rule{name_suffix}:\n"
        "• **RAC ya WL ≥ 75% confirm chance:** Direct **1-PNR** book karna best hai — seat/train change ka jhanjhat nahi hota.\n"
        "• **WL < 50% chance:** Risk mat lo — pehle **Confirmed 2-PNR Split** (especially **Same-Train Split**) ya **Cross-Class Upgrade (`3E`/`3A`)** dekho.\n"
        "• **Urgent kal ki travel:** Journey se 1 din pehle **Agent Tatkal** (`10:30 AM AC / 11:30 AM SL`) try karein.\n\n"
        "Route aur date batayein — main live numbers dekh kar exact decision de dunga!"
        if lang != "en"
        else f"Quick decision rule{name_suffix}:\n"
        "• **RAC or ≥75% WL chance:** Stick with **Direct 1-PNR**.\n"
        "• **<50% WL chance:** Prefer a **Confirmed 2-PNR Split** (especially Same-Train Split) or nearby class (`3E`/`3A`).\n"
        "• **Urgent next-day travel:** Aim for **Agent Tatkal** (`10:30 AM AC / 11:30 AM SL`)."
    )
    return {
        "reply": reply,
        "quickSuggestions": ["Delhi se Mumbai kal 3A split", "Delhi se Jodhpur kal SL 3A"],
        "recommendedTrainNumber": None,
        "recommendedClass": None,
    }


def advise_class_comfort(
    prompt: str,
    ctx: dict[str, Any] | None,
    lang: str,
    name_suffix: str,
) -> dict[str, Any]:
    lower = prompt.lower()
    trains = (ctx or {}).get("trains") or []
    passengers = (ctx or {}).get("passengers") or []
    has_senior = any(
        isinstance(p.get("age"), (int, float)) and (
            (str(p.get("gender") or "").upper() == "F" and p["age"] >= 45)
            or p["age"] >= 60
        )
        for p in passengers
    ) or bool(re.search(r"\b(senior|mummy|papa|mother|father|parents|bujurg|elder|aged|6\d|7\d)\b", lower))

    live_class_note = ""
    rec_no: str | None = None
    rec_cls: str | None = None
    if trains:
        by_cls: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for tr in trains:
            for ca in tr.get("classAvailability") or []:
                c_code = str(ca.get("travelClass") or "").upper()
                if c_code and c_code not in by_cls:
                    by_cls[c_code] = (tr, ca)
                elif c_code in by_cls and ca.get("category") == "AVAILABLE" and by_cls[c_code][1].get("category") != "AVAILABLE":
                    by_cls[c_code] = (tr, ca)
        if by_cls:
            lines = []
            for code in ["SL", "3E", "3A", "2A", "1A", "CC"]:
                if code in by_cls:
                    tr, ca = by_cls[code]
                    lines.append(f"• **{code}:** {tr.get('trainNumber')} — {_describe_class_status(ca)}")
                    if not rec_no and ca.get("category") == "AVAILABLE" and (not has_senior or code in {"3A", "2A", "1A"}):
                        rec_no, rec_cls = str(tr.get("trainNumber")), code
            if lines:
                live_class_note = "\n\n**Aapke current route par live status:**\n" + "\n".join(lines[:4])

    if re.search(r"\b(berth|seat|lower|side\s*lower|upper|middle)\b", lower):
        reply = (
            f"Best **Berth Selection Guide**{name_suffix}:\n"
            "• **Senior Citizens / Parents:** Hamesha **Lower Berth (`LB`)** select karein — aur agar Male 60+ / Female 45+ (max 2 pax) hain to **`SS` (Senior Citizen) Quota** me lower berth guaranteed milne ka best chance hota hai.\n"
            "• **Solo Travelers:** **Side Lower (`SL`)** ya **Side Upper (`SU`)** sabse zyada privacy deti hai (overnight ke liye `SU` undisturbed rehti hai).\n"
            "• **Couples / Family (4 log):** 2 Lower + 2 Upper (`LB`/`UB`) ya 1 Side Lower + Side Upper best rehta hai.{live}"
            if lang != "en"
            else f"**Berth Selection Guide**{name_suffix}:\n"
            "• **Seniors/Parents:** Always pick **Lower Berth (`LB`)** and try **`SS` Quota** (Male 60+, Female 45+, max 2 pax).\n"
            "• **Solo:** **Side Lower (`SL`)** for views/space or **Side Upper (`SU`)** for undisturbed sleep.\n"
            "• **Families:** Mix `LB` + `UB` to keep everyone in the same bay.{live}"
        ).format(live=live_class_note)
    elif "3e" in lower or "economy" in lower:
        senior_tip = (
            " **Senior citizens / parents ke liye `3A` zyada comfortable rahegi** kyunki `3E` ki berths aur aisle thode narrow hote hain."
            if has_senior
            else " Solo ya budget AC travel ke liye **`3E` value-for-money** hai (3A se ~8–10% sasta, individual AC vents & reading light), lekin **family/seniors ke liye `3A` zyada spacious** hoti hai."
        )
        reply = (
            f"**3E (3AC Economy) vs 3A (3AC) Comparison**{name_suffix}:\n"
            "• **3E:** 83 berths/coach, naye modern coaches + bottle holder + USB port, fare ~8–10% kam, par berth width & passage thoda tight hota hai.\n"
            "• **3A:** 72 berths/coach, zyada legroom & wider berths, family/luggage ke liye zyada comfortable.\n"
            f"• **Verdict:**{senior_tip}{live_class_note}"
            if lang != "en"
            else f"**3E vs 3A Comparison**{name_suffix}:\n"
            "• **3E:** Newer coaches & ~8–10% cheaper, but 83 berths/coach means slightly narrower berths & aisle.\n"
            "• **3A:** 72 berths/coach with noticeably better legroom and comfort for families & seniors.{live_class_note}"
        )
    else:
        reply = (
            f"**Train Class Guide (SL vs 3E vs 3A vs 2A)**{name_suffix}:\n"
            "• **SL (Sleeper):** Sabse sasta budget option, non-AC, daytime short trips ya budget travel ke liye.\n"
            "• **3E (3AC Economy):** Budget AC — naye coaches, ~10% sasta, solo travelers ke liye mast.\n"
            "• **3A (3AC):** Best all-rounder — AC + linen + achha comfort (most popular for families & overnight).\n"
            "• **2A (2AC):** No middle berth, curtains for privacy — senior citizens aur long overnight journeys (14h+) ke liye top choice!"
            f"{' (Senior citizen traveler ke liye **3A ya 2A + Lower Berth** best rahega!)' if has_senior else ''}"
            f"{live_class_note}"
            if lang != "en"
            else f"**Class Comfort Guide**{name_suffix}:\n"
            "• **SL:** Budget non-AC.\n"
            "• **3E:** Modern budget AC (~10% cheaper, slightly narrower).\n"
            "• **3A:** Best value AC for families & overnight trips.\n"
            "• **2A:** No middle berth + curtains — ideal for seniors & 14h+ journeys.{live_class_note}"
        )

    return {
        "reply": reply,
        "quickSuggestions": ["3A me dekho", "2A me dekho", "Family ke liye kaunsi best hai?"],
        "recommendedTrainNumber": rec_no,
        "recommendedClass": rec_cls,
    }


def advise_family_senior_best(
    prompt: str,
    ctx: dict[str, Any] | None,
    lang: str,
    name_suffix: str,
) -> dict[str, Any]:
    trains = (ctx or {}).get("trains") or []
    passengers = (ctx or {}).get("passengers") or []
    quota = str((ctx or {}).get("quota") or "GN").upper()

    if not trains:
        reply = (
            f"Senior citizens aur family ke liye 3 golden tips{name_suffix}:\n"
            "1. **Comfortable Timing:** Aisi train chunein jiska arrival **subah 6 AM – raat 10 PM** ke beech ho (raat 1–4 AM arrival avoid karein).\n"
            "2. **Class & Berth:** **3A ya 2A** me **Lower Berth (`LB`)** prefer karein (`3E` thoda narrow padta hai).\n"
            "3. **Senior Citizen Quota (`SS`):** Male 60+ / Female 45+ (max 2 pax) ke liye `SS` quota zaroor check karein!\n\n"
            "Apna route aur date batayein — main sabse comfortable train filter karke suggest kar dunga!"
            if lang != "en"
            else f"Top 3 tips for families & seniors{name_suffix}: pick **06:00–22:00 arrivals**, prefer **3A/2A Lower Berth**, and check **`SS` (Senior Citizen) Quota** (Male 60+ / Female 45+). Share your route & date and I'll pick the most comfortable train!"
        )
        return {
            "reply": reply,
            "quickSuggestions": ["Delhi se Mumbai kal 3A", "Delhi se Jaipur kal 3A"],
            "recommendedTrainNumber": None,
            "recommendedClass": None,
        }

    scored = sorted(
        trains,
        key=lambda tr: _train_decision_score(tr, family_mode=True)[0],
        reverse=True,
    )
    best = scored[0]
    best_cls = _pick_best_class(best, prefer_ac=True)
    offer, rec_no, rec_cls = _format_booking_offer(best, best_cls, lang)

    why_parts: list[str] = []
    if not _is_odd_night_hour(best.get("arrivalTime")) and not _is_odd_night_hour(best.get("departureTime")):
        why_parts.append(f"comfortable timing ({best.get('departureTime')} → {best.get('arrivalTime')})")
    if best_cls and best_cls.get("category") == "AVAILABLE":
        why_parts.append("confirmed seat available hai" if lang != "en" else "confirmed seats available")
    elif best_cls:
        why_parts.append(_describe_class_status(best_cls))

    ss_note = ""
    if quota == "GN" and (
        re.search(r"\b(senior|mummy|papa|mother|father|parents|bujurg|6\d|7\d)\b", prompt.lower())
        or any(isinstance(p.get("age"), (int, float)) and p["age"] >= 60 for p in passengers)
    ):
        ss_note = (
            "\n• **Senior Tip:** Agar passengers Male 60+ / Female 45+ (max 2) hain, to **`SS` (Senior Citizen) Quota** check karein — Lower Berth milne ka best chance hota hai!"
            if lang != "en"
            else "\n• **Senior Tip:** Check **`SS` Quota** (Male 60+, Female 45+, max 2 pax) for guaranteed Lower Berth allocation!"
        )

    reply = (
        f"Family / Senior Citizens ke liye is route par **best pick**{name_suffix}:\n"
        f"🚆 **{best.get('trainNumber')} {best.get('trainName')}** ({best.get('fromStnCode')} → {best.get('toStnCode')}, {best.get('duration')}h)\n"
        f"• **Kyun best hai:** {', '.join(why_parts)} — odd-hour arrival se bachaav aur comfortable travel.\n"
        f"• **Status:** {_describe_class_status(best_cls)}{ss_note}{offer}"
        if lang != "en"
        else f"Best train for **families & seniors** on this route{name_suffix}:\n"
        f"🚆 **{best.get('trainNumber')} {best.get('trainName')}** ({best.get('fromStnCode')} → {best.get('toStnCode')}, {best.get('duration')}h)\n"
        f"• **Why:** {', '.join(why_parts)}.\n"
        f"• **Status:** {_describe_class_status(best_cls)}{ss_note}{offer}"
    )
    return {
        "reply": reply,
        "quickSuggestions": ["Haan book krdo", "Senior Citizen quota dekho", "3E vs 3A me kya farak hai?"],
        "recommendedTrainNumber": rec_no,
        "recommendedClass": rec_cls,
    }


def advise_wl_types_quota(
    prompt: str,
    ctx: dict[str, Any] | None,
    lang: str,
    name_suffix: str,
) -> dict[str, Any]:
    reply = (
        f"IRCTC Waitlist & RAC Confirmation Priority{name_suffix} (Sabse jaldi kaunsa confirm hota hai):\n"
        "1. **RAC (Reservation Against Cancellation):** Sabse safe! Board kar sakte ho (Side Lower share) aur chart tak full berth milne ka **85–95% chance** hota hai.\n"
        "2. **GNWL (General Waiting List):** Sabse zyada quota — sabse fast confirm hoti hai (origin se destination ya major route par).\n"
        "3. **RLWL (Remote Location WL):** Beech ke major junctions ke liye — quota chhota hota hai, medium confirmation chance.\n"
        "4. **PQWL (Pooled Quota WL):** Short intermediate stretches — **sabse kam confirmation chance** (WL 10+ par bhi risky ho sakta hai).\n"
        "5. **TQWL / CKWL (Tatkal WL):** Direct confirm nahi hoti (GNWL ke baad aati hai), isliye **TQWL 5+ avoid** karna chahiye!\n\n"
        "💡 **Pro Tip:** Jab PQWL/RLWL high ho, to humara **1-PNR Previous Boarding Hack** ya **Confirmed 2-PNR Split** check karein — aksar confirmed seat mil jati hai!"
        if lang != "en"
        else f"IRCTC Waitlist Confirmation Priority{name_suffix}:\n"
        "1. **RAC:** Highest safety — guaranteed boarding + ~85–95% upgrade to full berth.\n"
        "2. **GNWL:** Largest quota — clears fastest.\n"
        "3. **RLWL:** Intermediate remote quota — moderate clearance.\n"
        "4. **PQWL:** Small pooled quota — slowest clearance (risky above WL 10).\n"
        "5. **TQWL (Tatkal WL):** Very low clearance — avoid above TQWL 5."
    )
    return {
        "reply": reply,
        "quickSuggestions": ["RAC lu ya split?", "Delhi se Mumbai kal 3A split", "Agent tatkal timing"],
        "recommendedTrainNumber": None,
        "recommendedClass": None,
    }


def advise_station_guide(
    prompt: str,
    ctx: dict[str, Any] | None,
    lang: str,
    name_suffix: str,
) -> dict[str, Any]:
    lower = prompt.lower()
    if any(k in lower for k in ("goa", "thvm", "mao", "krmi", "madgaon", "thivim", "karmali", "vasco", "गोवा")):
        reply = (
            f"**Goa Station Guide**{name_suffix} (Area ke hisaab se sahi station chunein):\n"
            "• **North Goa (Baga, Calangute, Anjuna, Candolim):** **`THVM` (Thivim)** sabse paas hai (~20–25 km)!\n"
            "• **Panaji / Old Goa:** **`KRMI` (Karmali)** best hai (~12 km).\n"
            "• **South Goa (Colva, Palolem, Benaulim) & Max Trains:** **`MAO` (Madgaon)** main junction hai — sabse zyada trains yahin rukti hain.\n"
            "• **Airport / Vasco side:** **`VSG` (Vasco Da Gama)**."
        )
        sugg = ["Mumbai se Goa kal 3A", "Delhi se Goa kal 3A"]
    elif any(k in lower for k in ("mumbai", "csmt", "mmct", "ltt", "bdts", "pnvl", "मुंबई")):
        reply = (
            f"**Mumbai Station Guide**{name_suffix}:\n"
            "• **`MMCT` (Mumbai Central) & `BDTS` (Bandra Terminus):** Western Railway — Delhi, Gujarat, Rajasthan ke liye best.\n"
            "• **`CSMT` (Chhatrapati Shivaji Maharaj Terminus):** South Mumbai — Pune, Goa (Konkan), Central/South India trains.\n"
            "• **`LTT` (Lokmanya Tilak Terminus):** Kurla/Central suburbs — UP, Bihar, MP, Goa ki sabse zyada express trains.\n"
            "• **`PNVL` (Panvel):** Navi Mumbai & Konkan/Goa fast boarding hub."
        )
        sugg = ["Mumbai se Delhi kal 3A", "Mumbai se Goa kal 3A"]
    elif any(k in lower for k in ("delhi", "ndls", "dli", "nzm", "anvt", "dee", "दिल्ली")):
        reply = (
            f"**Delhi Station Guide**{name_suffix}:\n"
            "• **`NDLS` (New Delhi):** Central Delhi (Metro Yellow/Airport Line) — Rajdhani, Shatabdi, Vande Bharat, Mumbai/Kolkata/South.\n"
            "• **`DLI` (Old Delhi) & `DEE` (Sarai Rohilla):** Rajasthan (Jodhpur, Jaipur, Bikaner, Jaisalmer) trains ka main hub!\n"
            "• **`NZM` (Hazrat Nizamuddin):** South Delhi — Goa, South India, Kota-Mumbai & MP trains.\n"
            "• **`ANVT` (Anand Vihar):** East Delhi/Noida — UP, Bihar, Jharkhand, Uttarakhand trains."
        )
        sugg = ["Delhi se Jodhpur kal 3A", "Delhi se Mumbai kal 3A"]
    elif any(k in lower for k in ("bangalore", "bengaluru", "sbc", "ypr", "smvb")):
        reply = (
            f"**Bengaluru Station Guide**{name_suffix}:\n"
            "• **`SBC` (KSR Bengaluru):** City center (Majestic Metro) — sabse convenient.\n"
            "• **`YPR` (Yesvantpur):** North/West Bengaluru — Delhi, Mumbai, North India long-distance trains.\n"
            "• **`SMVB` (SMVT Bengaluru):** East Bengaluru (Whitefield/Indiranagar side) — modern airport-style terminal."
        )
        sugg = ["Bengaluru se Delhi kal 3A", "Bengaluru se Chennai kal CC"]
    else:
        reply = (
            f"**Major City Station Tips**{name_suffix}:\n"
            "• **Goa:** North Goa ke liye `THVM`, Panaji ke liye `KRMI`, South Goa / max trains ke liye `MAO`.\n"
            "• **Delhi:** Central `NDLS`, Rajasthan trains `DLI`/`DEE`, South/West `NZM`, UP/Bihar `ANVT`.\n"
            "• **Mumbai:** Delhi/Gujarat `MMCT`/`BDTS`, Goa/Pune `CSMT`/`LTT`/`PNVL`.\n\n"
            "Kis city ke stations ke baare me jaanna hai? Naam likh dein!"
        )
        sugg = ["Goa me kaunsa station best hai?", "Delhi stations guide", "Mumbai stations guide"]

    return {
        "reply": reply,
        "quickSuggestions": sugg,
        "recommendedTrainNumber": None,
        "recommendedClass": None,
    }


def advise_recommend_best(
    prompt: str,
    ctx: dict[str, Any] | None,
    lang: str,
    name_suffix: str,
) -> dict[str, Any]:
    trains = (ctx or {}).get("trains") or []
    splits = (ctx or {}).get("confirmedSplits") or []
    route_label = str((ctx or {}).get("routeLabel") or "")

    if not trains:
        reply = (
            f"Bilkul madad karunga{name_suffix}! 😊 Bas mujhe **From → To aur Date** bata dein (jaise `Delhi se Mumbai kal 3A`), phir main saari trains analyze karke aapko **#1 Best Train** aur reason ke saath suggest kar dunga!"
            if lang != "en"
            else f"Happy to help you decide{name_suffix}! 😊 Share your **From → To and date** (e.g. `Delhi to Mumbai tomorrow 3A`) and I'll analyze every train to pick the #1 option for you."
        )
        return {
            "reply": reply,
            "quickSuggestions": ["Delhi se Mumbai aaj confirm ticket", "Delhi se Jodhpur kal 3A", "Mumbai se Goa kal 3A"],
            "recommendedTrainNumber": None,
            "recommendedClass": None,
        }

    scored = sorted(trains, key=lambda tr: _train_decision_score(tr)[0], reverse=True)
    top = scored[0]
    top_cls = _pick_best_class(top)
    backup = scored[1] if len(scored) > 1 else None
    backup_cls = _pick_best_class(backup) if backup else None
    top_cat = str((top_cls or {}).get("category") or "NO_DATA").upper()
    top_pct = (top_cls or {}).get("confirmationPercentage")

    # If direct is risky WL and a confirmed 2-PNR split exists, spotlight the split!
    if top_cat == "WL" and (not isinstance(top_pct, (int, float)) or top_pct < 55) and splits:
        sp = splits[0]
        fare_s = _fmt_fare(sp.get("totalFare"))
        reply = (
            f"Agar main aapki jagah hota{name_suffix}{f' ({route_label})' if route_label else ''}, to **risky direct WL ke bajay Confirmed 2-PNR Split** book karta!\n"
            f"🏆 **#1 Safe Choice (Confirmed Split via {sp.get('hubStation')}):** **{sp.get('leg1Train')} → {sp.get('leg2Train')}**{f' ({fare_s})' if fare_s else ''} — dono PNRs 100% confirmed hain.\n"
            f"📌 **Direct Backup:** **{top.get('trainNumber')} {top.get('trainName')}** ({_describe_class_status(top_cls)}).\n\n"
            "Split PNR 1 abhi book karne ke liye **`split pnr 1 book krdo`** likhein!"
            if lang != "en"
            else f"If I were booking this{name_suffix}, I'd pick the **Confirmed 2-PNR Split via {sp.get('hubStation')}** (**{sp.get('leg1Train')} → {sp.get('leg2Train')}**) over risky waitlist!\n"
            f"📌 **Direct Backup:** **{top.get('trainNumber')} {top.get('trainName')}** ({_describe_class_status(top_cls)})."
        )
        return {
            "reply": reply,
            "quickSuggestions": ["Split PNR 1 book krdo", "Split dikhao", "Agla din check karo"],
            "recommendedTrainNumber": str(top.get("trainNumber") or ""),
            "recommendedClass": str((top_cls or {}).get("travelClass") or "") or None,
        }

    offer, rec_no, rec_cls = _format_booking_offer(top, top_cls, lang)
    backup_line = (
        f"\n📌 **Backup Option:** **{backup.get('trainNumber')} {backup.get('trainName')}** ({backup.get('departureTime')} → {backup.get('arrivalTime')} · {_describe_class_status(backup_cls)})"
        if backup
        else ""
    )

    verdict_reason = (
        "confirmed seat + sabse balanced timing & fare"
        if top_cat == "AVAILABLE"
        else "highest confirmation chance aur achha schedule"
    )
    if lang == "en":
        reply = (
            f"Here's my clear **#1 Recommendation**{name_suffix}:\n"
            f"🏆 **{top.get('trainNumber')} {top.get('trainName')}** ({top.get('departureTime')} → {top.get('arrivalTime')}, {top.get('duration')}h)\n"
            f"• **Status:** {_describe_class_status(top_cls)}\n"
            f"• **Why:** Best balance of confirmation safety, travel time, and fare.{backup_line}{offer}"
        )
    else:
        reply = (
            f"Meri **#1 Best Recommendation**{name_suffix}:\n"
            f"🏆 **{top.get('trainNumber')} {top.get('trainName')}** ({top.get('departureTime')} → {top.get('arrivalTime')}, {top.get('duration')}h)\n"
            f"• **Status:** {_describe_class_status(top_cls)}\n"
            f"• **Kyun choose karein:** {verdict_reason}.{backup_line}{offer}"
        )

    return {
        "reply": reply,
        "quickSuggestions": ["Haan book krdo", "Top 2 trains compare karo", "Family ke liye kaunsi best hai?"],
        "recommendedTrainNumber": rec_no,
        "recommendedClass": rec_cls,
    }
