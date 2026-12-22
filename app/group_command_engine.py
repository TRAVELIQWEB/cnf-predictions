"""
Advanced Multi-Clause Hinglish & English Bulk Command Engine for Group Bookings.

Handles complex compound prompts like:
  - "duplicates hata do, infants nikal do, 50+ aur sabhi ladies ko lower berth do,
     males under 35 ko upper berth, Rohit ko chhod kar sabko veg meal aur surname wise sort karo"
  - "R K Srivastava ko male kar do aur Priya ka seat SL aur age 30 kar do"
  - "row 1 se 5 tak jain meal, row 11 gender male, last 2 rows delete karo"
  - "jinka seat blank hai unko SL de do, non-veg ko veg me badal do"
  - "keep only seniors" / "sirf Sharma family rakho"
  - "add Neha Verma 26 F SL and Karan Verma 29 M UP"
"""

from __future__ import annotations

import re
from typing import Any, Callable


def _extract_seat_code(s: str) -> str | None:
    if re.search(r"\b(?:side\s*lower|side\s*lwr|sl)\b", s):
        return "SL"
    if re.search(r"\b(?:side\s*upper|side\s*up|su)\b", s):
        return "SU"
    if re.search(r"\b(?:lower\s*berth|lower|lwr|lb|niche|neeche)\b", s):
        return "LB"
    if re.search(r"\b(?:middle\s*berth|middle|mid|mb|beech)\b", s):
        return "MB"
    if re.search(r"\b(?:upper\s*berth|upper|upr|upar|oopar|ub|up)\b", s):
        return "UP"
    if re.search(r"\b(?:window\s*seat|window|khidki|ws)\b", s):
        return "WS"
    return None


def _extract_meal_code(s: str) -> str | None:
    if re.search(
        r"\b(?:no\s*food|no\s*meal|dont\s*want\s*food|without\s*food|bina\s*khana|khana\s*nahi|food\s*nahi|food\s*hata\w*|khana\s*hata\w*|meal\s*hata\w*|no\s*catering)\b",
        s,
    ):
        return "D"
    if re.search(r"\b(?:non[\s\-]?veg\s*diabetic|diabetic\s*non[\s\-]?veg)\b", s):
        return "G"
    if re.search(r"\b(?:veg\s*diabetic|diabetic\s*veg)\b", s):
        return "F"
    if re.search(r"\b(?:non[\s\-]?veg|nonveg|non\s*vegetarian|chicken|egg)\b", s):
        return "N"
    if re.search(r"\bjain(?:\s*(?:food|meal|khana))?\b", s):
        return "J"
    if re.search(r"\b(?:tea\s*/\s*coffee|tea|coffee|chai)\b", s):
        return "T"
    if re.search(r"\b(?:evening\s*snacks?|snacks?)\b", s):
        return "E"
    if re.search(r"\b(?:veg|vegetarian|shakahari)(?:\s*(?:food|meal|khana))?\b", s):
        return "V"
    return None


def _extract_gender_target_value(s: str) -> str | None:
    if re.search(r"\b(?:transgender|trans|tg)\b", s):
        return "Trans"
    if re.search(r"\b(?:female|woman|women|lady|ladies|girl|girls|mahila\w*|aurat\w*)\b", s):
        return "Female"
    if re.search(r"\b(?:male|man|men|gent|gents|boy|boys|purush\w*)\b", s):
        return "Male"
    return None


def _split_compound_clauses(command: str) -> list[str]:
    """Split compound multi-action Hinglish/English commands cleanly without breaking
    '50+ aur ladies ko LB', 'row 2, 5 delete', or 'except Rohit and Deepak'."""
    raw = (command or "").strip()
    if not raw:
        return []

    # 1. Always split on newlines and semicolons
    chunks: list[str] = []
    for part in re.split(r"[\n;]+", raw):
        part = part.strip()
        if not part:
            continue
        # 2. Protect comma-separated row numbers ("row 2, 5, 7") & "X aur Y ko" selector joins
        #    Split on ", " or " aur " or " and " or " then " or " fir " or " phir "
        #    ONLY when the right-hand side looks like a new action/clause (not just a number or a single paired noun)
        tokens = re.split(
            r"\s*(?:,|(?:\b(?:aur|and|then|fir|phir|also|plus)\b))\s*",
            part,
            flags=re.IGNORECASE,
        )
        merged: list[str] = []
        for tok in tokens:
            tok = tok.strip()
            if not tok:
                continue
            if not merged:
                merged.append(tok)
                continue
            prev = merged[-1]
            # Keep pure numbers glued to previous ("row 2, 5, 7 delete")
            if re.fullmatch(r"\d+(?:\s*(?:hata\w*|delete|remove))?", tok, re.IGNORECASE) and re.search(
                r"\b(?:row|rows|sr|no\.?)\s*\d+", prev, re.IGNORECASE
            ):
                merged[-1] = f"{prev}, {tok}"
                continue
            # Keep paired target selectors glued when previous clause has NO action yet
            # e.g. "50+ aur sabhi ladies ko lower berth do" -> prev="50+" (no action!), tok="sabhi ladies ko lower berth do"
            action_verb_re = re.compile(
                r"\b(?:lb|mb|up|ub|sl|su|ws|lower|upper|middle|window|berth|seat|veg|non[\s\-]?veg|jain|food|meal|khana|tea|snacks|hata\w*|remove|delete|clear|nikal\w*|short\w*|fix|sort|group|order|add|jod\w*|keep|rakho|age|naam|name|rename|change|replace|set|kar\s*do|krdo|kardo|karo|de\s*do|do|male|female|trans)\b",
                re.IGNORECASE,
            )
            # Exception: "50+ aur sabhi ladies ko LB" -> prev has NO verb/value, only selector!
            prev_has_action = bool(action_verb_re.search(prev))
            # Exception 2: "except Rohit and Deepak" -> tok is just a short name after "except"
            prev_ends_except = bool(
                re.search(r"\b(?:except|chhod\s*kar|chhodkar|siway|without|bina)\b[^,;]*$", prev, re.IGNORECASE)
            )
            tok_is_just_name = bool(re.fullmatch(r"[A-Za-z][A-Za-z.\s]{1,22}", tok)) and not action_verb_re.search(tok)
            if (not prev_has_action) or (prev_ends_except and tok_is_just_name):
                merged[-1] = f"{prev} and {tok}"
            else:
                merged.append(tok)
        chunks.extend(merged)
    return chunks


def _parse_row_indices(s: str, total_rows: int) -> set[int]:
    """Parse 'row 1 se 5', 'rows 2 to 6', 'row 2, 5, 7', 'first 3 rows', 'last 2 rows' -> 0-based indices."""
    idxs: set[int] = set()
    # Range: "row 1 se 5" / "rows 2 to 6" / "row 2-5"
    for rm in re.finditer(
        r"\b(?:rows?|sr\.?|no\.?)\s*(\d{1,3})\s*(?:se|to|\-|–)\s*(\d{1,3})\b",
        s,
        re.IGNORECASE,
    ):
        a, b = int(rm.group(1)), int(rm.group(2))
        lo, hi = min(a, b), max(a, b)
        for n in range(lo, hi + 1):
            if 1 <= n <= total_rows:
                idxs.add(n - 1)

    # First N / Last N rows
    fm = re.search(r"\b(?:first|pehli|pehle|starting|top)\s*(\d{1,2})\s*(?:rows?|pax|passengers?|log\w*)?\b", s, re.IGNORECASE)
    if fm:
        for i in range(min(total_rows, int(fm.group(1)))):
            idxs.add(i)
    lm = re.search(r"\b(?:last|aakhri|akhri|bottom|end)\s*(\d{1,2})\s*(?:rows?|pax|passengers?|log\w*)?\b", s, re.IGNORECASE)
    if lm:
        cnt = min(total_rows, int(lm.group(1)))
        for i in range(total_rows - cnt, total_rows):
            idxs.add(i)

    # Individual row list: "row 3, 5, 7" / "row 11"
    if not idxs:
        for rm in re.finditer(r"\b(?:rows?|sr\.?|no\.?)\s*([\d,\s&]+)", s, re.IGNORECASE):
            for n_str in re.findall(r"\d+", rm.group(1)):
                n = int(n_str)
                if 1 <= n <= total_rows:
                    idxs.add(n - 1)
    return idxs


def _find_excluded_indices(clause: str, rows: list[dict[str, Any]]) -> set[int]:
    """Handle 'except Rohit', 'Rohit aur Deepak ko chhod kar', 'siway Priya'."""
    excl: set[int] = set()
    m1 = re.search(r"\b(?:except|without|siway|alawa|besides)\s+([a-z][a-z\s.&,]{1,45})$", clause, re.IGNORECASE)
    m2 = re.search(r"([a-z][a-z\s.&,]{1,45}?)\s+(?:ko\s+)?(?:chhod\s*kar|chhodkar|chod\s*kar|chodkar)\b", clause, re.IGNORECASE)
    raw_names = (m1.group(1) if m1 else "") or (m2.group(1) if m2 else "")
    if not raw_names:
        return excl
    # Strip leading filler words from captured Hindi prefix
    raw_names = re.sub(r"\b(?:sabko|sabka|all|everyone|veg|non[\s\-]?veg|jain|lb|ub|up|sl|su|meal|food|seat|berth|kar\s*do|de\s*do)\b", " ", raw_names, flags=re.IGNORECASE)
    parts = [p.strip().lower() for p in re.split(r"\s*(?:,|and|aur|&)\s*", raw_names) if len(p.strip()) >= 3]
    for idx, r in enumerate(rows):
        nm = str(r.get("name") or "").lower()
        if any(p in nm for p in parts):
            excl.add(idx)
    return excl


def _select_target_indices(
    clause: str,
    rows: list[dict[str, Any]],
    validate_fn: Callable[[dict[str, Any]], list[str]],
    *,
    ignore_gender_as_filter: bool = False,
) -> tuple[list[int], str]:
    """Determine WHICH passenger rows a clause targets (returns 0-based indices + human label)."""
    lower = clause.lower()
    total = len(rows)
    if total == 0:
        return [], "0 rows"

    excluded = _find_excluded_indices(clause, rows)

    # Strip exclusion phrase so excluded name isn't matched as a positive target!
    pos_clause = re.sub(
        r"\b(?:except|without|siway|alawa|besides)\s+[a-z][a-z\s.&,]{1,45}$",
        " ",
        lower,
    )
    pos_clause = re.sub(
        r"[a-z][a-z\s.&,]{1,45}?\s+(?:ko\s+)?(?:chhod\s*kar|chhodkar|chod\s*kar|chodkar)\b",
        " ",
        pos_clause,
    )

    # 1. Explicit row numbers / ranges
    row_idxs = _parse_row_indices(pos_clause, total)
    if row_idxs:
        final = sorted(i for i in row_idxs if i not in excluded)
        return final, f"{len(final)} selected row(s)"

    # 2. Error / Invalid rows / Missing field rows
    if re.search(r"\b(?:invalid|error|galat|wrong)\s*(?:rows?|pax|passengers?)?\b", pos_clause):
        final = [i for i, r in enumerate(rows) if i not in excluded and bool(validate_fn(r))]
        return final, f"{len(final)} invalid row(s)"

    if re.search(r"\b(?:missing|blank|empty|khali|nahi\s*hai)\b", pos_clause):
        if re.search(r"\b(?:gender|sex)\b", pos_clause):
            final = [i for i, r in enumerate(rows) if i not in excluded and not r.get("gender")]
            return final, f"{len(final)} missing-gender row(s)"
        if re.search(r"\b(?:seat|berth)\b", pos_clause):
            final = [i for i, r in enumerate(rows) if i not in excluded and not r.get("seat")]
            return final, f"{len(final)} empty-seat row(s)"
        if re.search(r"\b(?:meal|food|khana)\b", pos_clause):
            final = [i for i, r in enumerate(rows) if i not in excluded and not r.get("meal")]
            return final, f"{len(final)} empty-meal row(s)"

    # 3. Replace value condition ("replace non-veg with veg", "non-veg ko veg kar do")
    rep_meal_m = re.search(
        r"\b(?:replace|change|badal\w*)\s+(non[\s\-]?veg|veg|jain|no\s*food)\s+(?:with|to|into|ko|se)\b|\b(non[\s\-]?veg|jain)\s+(?:walo\w*\s+|wale\s+)?ko\s+(?:veg|jain|no\s*food)\b",
        pos_clause,
    )
    if rep_meal_m:
        src_meal = _extract_meal_code(rep_meal_m.group(1) or rep_meal_m.group(2) or "")
        if src_meal:
            final = [i for i, r in enumerate(rows) if i not in excluded and r.get("meal") == src_meal]
            return final, f"{len(final)} {src_meal}-meal row(s)"

    # 4. Combined Demographic Filters (Age + Gender + Seniors/Kids/Infants!)
    #    Handles BOTH union ("50+ aur sabhi ladies") AND intersection ("males under 35")!
    has_senior_kw = bool(re.search(r"\b(?:senior|seniors|elder|elders|elderly|bujurg|old\s*age)\b", pos_clause))
    has_child_kw = bool(re.search(r"\b(?:child|children|kid|kids|bacche|bachche)\b", pos_clause))
    has_infant_kw = bool(re.search(r"\b(?:infant|infants|baby|babies|0\s*[-to]+\s*4)\b", pos_clause))

    # Dynamic Age threshold: "50+", "above 55", "55 se upar", "over 50", "age >= 50"
    age_min: int | None = None
    age_max: int | None = None
    m_min = re.search(
        r"(?:\b(\d{1,2})\s*\+|\b(?:above|over|older\s*than|greater\s*than|more\s*than|>=|>)\s*(\d{1,2})\b|\b(\d{1,2})\s*(?:se\s*(?:upar|zyada|jyada|bade|bada|above)|plus)\b)",
        pos_clause,
    )
    if m_min:
        age_min = int(next(g for g in m_min.groups() if g))
    m_max = re.search(
        r"(?:\b(?:under|below|younger\s*than|less\s*than|<=|<)\s*(\d{1,2})\b|\b(\d{1,2})\s*(?:se\s*(?:kam|chote|chota|niche|below))\b)",
        pos_clause,
    )
    if m_max:
        age_max = int(next(g for g in m_max.groups() if g))
    m_rng = re.search(r"\b(?:age\s*)?(\d{1,2})\s*(?:to|se|\-)\s*(\d{1,2})\b", pos_clause)
    if m_rng and not re.search(r"\b(?:row|rows|sr)\s*\d", pos_clause):
        a1, a2 = int(m_rng.group(1)), int(m_rng.group(2))
        if 1 <= a1 < a2 <= 100:
            age_min, age_max = a1, a2

    filter_gender: str | None = None
    if not ignore_gender_as_filter:
        if re.search(r"\b(?:female|females|woman|women|lady|ladies|girls?|mahila\w*|aurat\w*)\b", pos_clause):
            filter_gender = "Female"
        elif re.search(r"\b(?:male|males|men|gents?|boys?|purush\w*)\b", pos_clause):
            filter_gender = "Male"

    has_age_cond = age_min is not None or age_max is not None or has_senior_kw or has_child_kw or has_infant_kw
    if has_age_cond or filter_gender:
        # Check if clause explicitly joins age & gender with OR/AND union ("50+ aur ladies", "elders and females")
        is_union = bool(
            has_age_cond
            and filter_gender
            and re.search(
                r"(?:senior|elder|bujurg|\d{1,2}\s*\+|above\s*\d|upar)[^,;]{0,18}\b(?:and|aur|or|ya)\b[^,;]{0,18}(?:female|lad|women|mahila|male|gent|men)"
                r"|(?:female|lad|women|mahila|male|gent|men)[^,;]{0,18}\b(?:and|aur|or|ya)\b[^,;]{0,18}(?:senior|elder|bujurg|\d{1,2}\s*\+|above\s*\d|upar)",
                pos_clause,
            )
        )

        def _matches_age(r: dict[str, Any]) -> bool:
            age = int(r.get("age") or 0)
            g = r.get("gender")
            if has_infant_kw:
                return 0 < age <= 4
            if has_child_kw:
                return 5 <= age <= 11
            if age_min is not None and age_max is not None:
                return age_min <= age <= age_max
            if age_min is not None:
                return age >= age_min
            if age_max is not None:
                return 0 < age <= age_max
            if has_senior_kw:
                return (g == "Female" and age >= 58) or age >= 60
            return True

        matched: list[int] = []
        for i, r in enumerate(rows):
            if i in excluded:
                continue
            ok_age = _matches_age(r) if has_age_cond else True
            ok_gen = (r.get("gender") == filter_gender) if filter_gender else True
            if is_union:
                if ok_age or ok_gen:
                    matched.append(i)
            else:
                if ok_age and ok_gen:
                    matched.append(i)

        desc_parts: list[str] = []
        if has_infant_kw:
            desc_parts.append("infants")
        elif has_child_kw:
            desc_parts.append("children")
        elif age_min is not None and age_max is not None:
            desc_parts.append(f"age {age_min}–{age_max}")
        elif age_min is not None:
            desc_parts.append(f"age {age_min}+")
        elif age_max is not None:
            desc_parts.append(f"age ≤{age_max}")
        elif has_senior_kw:
            desc_parts.append("seniors")
        if filter_gender:
            desc_parts.append(f"{filter_gender.lower()}s")
        joiner = " / " if is_union else " "
        return matched, f"{len(matched)} {joiner.join(desc_parts)}"

    # 5. Match Specific Passenger Name OR Family Surname from existing table!
    #    (Skip if explicit "all / sabko / everyone" is present)
    is_explicit_all = bool(
        re.search(r"\b(?:sabko|sabka|sabhi|sabke|all|everyone|everybody|poore|pure|whole|entire)\b", pos_clause)
    )
    if not is_explicit_all:
        # Score best matching existing passenger names or surnames inside pos_clause
        exact_hits: list[int] = []
        token_hits: list[int] = []
        clause_words = set(re.findall(r"[a-z]{3,}", pos_clause))
        stop_words = {
            "set", "make", "give", "assign", "change", "update", "karo", "kro", "krdo", "kardo",
            "kar", "dedo", "remove", "delete", "hatao", "hata", "nikal", "seat", "berth", "meal",
            "food", "khana", "veg", "nonveg", "jain", "lower", "upper", "middle", "side", "window",
            "male", "female", "trans", "gender", "age", "name", "naam", "family", "surname", "only",
            "sirf", "rakho", "keep", "please", "pls", "for", "the", "with", "from", "into", "wala",
            "wale", "walo", "sab", "all",
        }
        meaningful_words = clause_words - stop_words

        for i, r in enumerate(rows):
            if i in excluded:
                continue
            nm = str(r.get("name") or "").strip().lower()
            if not nm:
                continue
            if len(nm) >= 4 and nm in pos_clause:
                exact_hits.append(i)
                continue
            nm_tokens = [t for t in nm.split() if len(t) >= 3]
            if nm_tokens and any(t in meaningful_words for t in nm_tokens):
                token_hits.append(i)

        if exact_hits:
            return exact_hits, f"{len(exact_hits)} matched passenger(s)"
        if token_hits:
            return token_hits, f"{len(token_hits)} matched passenger(s)"

    # 6. Default: ALL passengers (minus any excluded!)
    final = [i for i in range(total) if i not in excluded]
    lbl = f"{len(final)} passenger(s)" + (f" (excluding {len(excluded)})" if excluded else "")
    return final, lbl


def execute_advanced_bulk_command(
    command: str,
    passengers: list[dict[str, Any]],
    *,
    clean_name_fn: Callable[[str], tuple[str, str | None]],
    infer_gender_fn: Callable[[str], str | None],
    parse_line_fn: Callable[[str], dict[str, Any] | None],
    validate_fn: Callable[[dict[str, Any]], list[str]],
    enrich_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Execute complex single or multi-clause Hinglish & English commands on passenger table."""
    cmd = (command or "").strip()
    rows = [dict(p) for p in passengers]

    if not cmd:
        enriched = enrich_fn(rows, source_summary="AI Bulk Command")
        return {
            **enriched,
            "reply": "Koi command likhein jaise `50+ aur ladies ko LB do, Rohit ko chhod kar sabko veg kar do`.",
            "applied": False,
        }

    clauses = _split_compound_clauses(cmd)
    actions_taken: list[str] = []

    for clause in clauses:
        cl = clause.strip()
        lower = cl.lower()
        if not cl:
            continue

        # A. Remove duplicates
        if re.search(
            r"\b(?:dup|duplicate|duplicates)\b.*\b(?:hata\w*|remove|delete|clear|clean|nikal\w*)\b|\b(?:remove|delete|clean|hata\w*)\s+duplicates?\b",
            lower,
        ):
            seen: set[tuple[str, int]] = set()
            kept: list[dict[str, Any]] = []
            removed = 0
            for r in rows:
                key = (str(r.get("name") or "").strip().lower(), int(r.get("age") or 0))
                if key[0] and key in seen:
                    removed += 1
                    continue
                seen.add(key)
                kept.append(r)
            rows = kept
            actions_taken.append(f"Removed {removed} duplicate(s)")
            continue

        # B. Auto-fix all names / IRCTC cleanup
        if re.search(
            r"\b(?:auto\s*fix|fix\s*all|naam\s*short\w*|16\s*char\w*|clean\s*all|sab\s*thik|sab\s*sahi|shorten\s*(?:all\s*)?names?)\b",
            lower,
        ):
            fixed_cnt = 0
            for r in rows:
                old_n = str(r.get("name") or "")
                new_n, _ = clean_name_fn(old_n)
                if new_n and new_n != old_n:
                    r["name"] = new_n
                    r["autoFixes"] = [*list(r.get("autoFixes") or []), f"Auto-fixed: '{old_n}' → '{new_n}'"]
                    fixed_cnt += 1
                if not r.get("gender"):
                    gh = infer_gender_fn(r.get("name") or "")
                    if gh:
                        r["gender"] = gh
                        fixed_cnt += 1
            actions_taken.append(f"Auto-fixed {fixed_cnt} field(s)")
            continue

        # C. Smart Sorting / Family Grouping ("sort by surname", "family wise group karo", "seniors ko upar lao", "sort by age")
        if re.search(r"\b(?:sort|order|arrange|group\s*(?:by|wise)|family\s*wise|surname\s*wise|seniors?\s*(?:ko\s*)?(?:upar|top|first))\b", lower):
            if re.search(r"\b(?:surname|family|last\s*name)\b", lower):
                rows.sort(
                    key=lambda r: (
                        (str(r.get("name") or "").strip().split(" ")[-1].lower() if str(r.get("name") or "").strip() else "zzz"),
                        -(int(r.get("age") or 0)),
                    )
                )
                actions_taken.append("Grouped passengers by family surname (keeps families in same 6-pax batch!)")
                continue
            if re.search(r"\b(?:age|senior|elder|bujurg|oldest|youngest)\b", lower):
                asc = bool(re.search(r"\b(?:asc|ascending|youngest|chote\s*se|kam\s*se|low\s*to\s*high)\b", lower))
                rows.sort(key=lambda r: int(r.get("age") or 0), reverse=not asc)
                actions_taken.append("Sorted by age " + ("(youngest first)" if asc else "(seniors/oldest first)"))
                continue
            if re.search(r"\b(?:name|naam|a\s*to\s*z|alpha)\b", lower):
                rows.sort(key=lambda r: str(r.get("name") or "").lower())
                actions_taken.append("Sorted alphabetically by name (A–Z)")
                continue
            if re.search(r"\b(?:gender|ladies|female)\b", lower):
                rows.sort(key=lambda r: (0 if r.get("gender") == "Female" else 1, -(int(r.get("age") or 0))))
                actions_taken.append("Grouped by gender")
                continue

        # D. Add new passenger(s) explicitly ("add Neha Verma 26 F SL") OR standalone full passenger line ("Karan Verma 29 M UP")
        looks_like_standalone_pax = bool(
            re.search(r"^[A-Za-z][A-Za-z.\s]{2,26}\s+\d{1,2}\s*[/\- ]?\s*(?:m|f|t|male|female|trans)\b", cl, re.IGNORECASE)
            and not re.search(
                r"\b(?:sabko|sabka|sabhi|all|everyone|duplicates?|infants?|seniors?|ladies|sort|group|clear|hata\w*|delete|remove|auto\s*fix|row|rows|rename|replace|except|chhod)\b",
                lower,
            )
        )
        if re.search(r"\b(?:add|jod\w*|daal\s*do|shamil\s*kar\w*|insert)\b", lower) or looks_like_standalone_pax:
            clean_add = re.sub(
                r"\b(?:add|jod\w*|daal\s*do|shamil\s*kar\w*|insert|karo|kro|krdo|kardo|please|pls)\b",
                " ",
                cl,
                flags=re.IGNORECASE,
            )
            added = 0
            for sub_p in re.split(r"\s+\b(?:and|aur)\b\s+|\n", clean_add, flags=re.IGNORECASE):
                parsed = parse_line_fn(sub_p)
                if parsed:
                    rows.append(parsed)
                    added += 1
            if added > 0:
                actions_taken.append(f"Added {added} passenger(s)")
                continue

        # E. Keep ONLY matching rows ("sirf seniors rakho", "keep only females", "only Sharma family")
        if re.search(r"\b(?:keep\s+only|only\s+keep|sirf\s+.+\s+rakh\w*|filter\s+only)\b", lower):
            idxs, lbl = _select_target_indices(cl, rows, validate_fn)
            if idxs:
                idx_set = set(idxs)
                before = len(rows)
                rows = [r for i, r in enumerate(rows) if i in idx_set]
                actions_taken.append(f"Kept only {lbl} (removed {before - len(rows)})")
                continue

        # F. Delete / Remove matching rows (NOTE: don't trigger on "food hata do" / "berth hata do"!)
        is_field_clear = bool(
            re.search(r"\b(?:food|meal|khana|seat|berth|preference|pref)\s*(?:hata\w*|remove|delete|clear|band)\b|\b(?:clear|remove|delete|hata\w*)\s+(?:all\s+)?(?:food|meal|khana|seat|berth)\b", lower)
        )
        if not is_field_clear and re.search(
            r"\b(?:delete|remove|drop|hata\w*|nikal\w*|separate|alag\s*kar\w*)\b",
            lower,
        ):
            idxs, lbl = _select_target_indices(cl, rows, validate_fn)
            if idxs:
                idx_set = set(idxs)
                before = len(rows)
                rows = [r for i, r in enumerate(rows) if i not in idx_set]
                actions_taken.append(f"Removed {before - len(rows)} row(s) ({lbl})")
                continue

        # G. Rename specific row or passenger ("row 3 ka naam Mahendra Singh kar do", "rename X to Y")
        ren_m = re.search(
            r"\b(?:naam|name|rename)\s+(?:change\s+(?:to\s+)?)?([A-Za-z][A-Za-z\s.]{2,30}?)\s*(?:kar\s*do|krdo|kardo|karo|set|rakh\w*)?$"
            r"|\brename\s+([A-Za-z][A-Za-z\s.]{2,25}?)\s+(?:to|as)\s+([A-Za-z][A-Za-z\s.]{2,30})$",
            cl,
            re.IGNORECASE,
        )
        if ren_m:
            if ren_m.group(2) and ren_m.group(3):
                src_q = ren_m.group(2).strip().lower()
                new_raw = ren_m.group(3).strip()
                new_clean, _ = clean_name_fn(new_raw)
                cnt = 0
                for r in rows:
                    if src_q in str(r.get("name") or "").lower():
                        r["name"] = new_clean
                        cnt += 1
                if cnt > 0:
                    actions_taken.append(f"Renamed {cnt} passenger(s) to '{new_clean}'")
                    continue
            elif ren_m.group(1):
                new_clean, _ = clean_name_fn(ren_m.group(1).strip())
                row_idxs = _parse_row_indices(lower, len(rows))
                if row_idxs and new_clean:
                    for i in row_idxs:
                        rows[i]["name"] = new_clean
                    actions_taken.append(f"Updated name to '{new_clean}' for {len(row_idxs)} row(s)")
                    continue

        # H. Update Age directly ("row 4 ka age 48 kar do", "Priya age 30", "age +1 badha do")
        age_delta_m = re.search(r"\b(?:age|umar)\s*([+\-])\s*(\d{1,2})\b|\b(?:age|umar)\s*(\d{1,2})\s*(?:saal\s*)?(badha\w*|kam\s*kar\w*|increase|decrease)\b", lower)
        if age_delta_m:
            if age_delta_m.group(1) and age_delta_m.group(2):
                delta = int(age_delta_m.group(2)) * (1 if age_delta_m.group(1) == "+" else -1)
            else:
                v = int(age_delta_m.group(3))
                delta = -v if re.search(r"kam|decrease", age_delta_m.group(4) or "") else v
            idxs, lbl = _select_target_indices(cl, rows, validate_fn)
            for i in idxs:
                cur_a = int(rows[i].get("age") or 0)
                if cur_a > 0:
                    rows[i]["age"] = max(1, min(120, cur_a + delta))
            actions_taken.append(f"Adjusted age by {delta:+d} for {lbl}")
            continue

        age_set_m = re.search(r"\b(?:age|umar)\s*(?:ko|to|=|:|is)?\s*(\d{1,2})\b", lower)
        if age_set_m and not re.search(r"\b(?:above|over|under|below|se\s*upar|se\s*kam|\+)\b", lower):
            new_age = int(age_set_m.group(1))
            if 1 <= new_age <= 120:
                # Strip the "age NN" part before selecting target so NN isn't read as row filter
                target_str = cl[: age_set_m.start()] + " " + cl[age_set_m.end() :]
                idxs, lbl = _select_target_indices(target_str, rows, validate_fn)
                if idxs:
                    for i in idxs:
                        rows[i]["age"] = new_age
                    actions_taken.append(f"Set age={new_age} for {lbl}")
                    continue

        # I. Update Gender explicitly ("R K Srivastava ko male kar do", "row 11 gender female", "missing gender -> Male")
        wants_gender_set = bool(
            re.search(
                r"\b(?:gender|sex)\s*(?:ko|to|=|:)?\s*(?:male|female|trans)\b"
                r"|\b(?:ko|to|as|set)\s+(?:male|female|trans|transgender)\s*(?:kar\s*do|krdo|kardo|karo|set|mark)?\b"
                r"|\b(?:missing|blank|empty)\s+gender\b.*\b(?:male|female|trans)\b",
                lower,
            )
        )
        if wants_gender_set:
            g_val = _extract_gender_target_value(lower)
            if g_val:
                # Strip the assigned gender keyword from the tail before matching passenger name/row
                target_str = re.sub(
                    r"\b(?:gender|sex)?\s*(?:ko|to|as|set|=|:)?\s*(?:male|female|transgender|trans)\s*(?:kar\s*do|krdo|kardo|karo|set|mark)?$",
                    " ",
                    cl,
                    flags=re.IGNORECASE,
                )
                idxs, lbl = _select_target_indices(
                    target_str, rows, validate_fn, ignore_gender_as_filter=True
                )
                if idxs:
                    for i in idxs:
                        rows[i]["gender"] = g_val
                    actions_taken.append(f"Set gender={g_val} for {lbl}")
                    continue

        # J. Seat / Berth AND/OR Meal Update on ANY Flexible Target Selector!
        clause_did_something = False

        # Seat clear or assign
        wants_seat_clear = bool(
            re.search(r"\b(?:seat|berth|preference|pref)\s*(?:clear|hata\w*|remove|none|reset)\b|\b(?:clear|remove|hata\w*|reset)\s+(?:all\s+)?(?:seat|berth)\b", lower)
        )
        seat_val = None if wants_seat_clear else _extract_seat_code(lower)

        # Meal clear or assign (handle "replace X with Y" / "X ko Y kar do" by reading destination AFTER with/to/ko!)
        wants_meal_clear = bool(
            re.search(r"\b(?:meal|food)\s*(?:clear|reset|none)\b|\b(?:clear|reset)\s+(?:all\s+)?(?:meal|food)\b", lower)
        )
        rep_target_m = re.search(
            r"\b(?:replace|change|badal\w*)\s+(?:non[\s\-]?veg|veg|jain|no\s*food)\s+(?:with|to|into|se|ko)\s+(.+)$"
            r"|\b(?:non[\s\-]?veg|jain)\s+(?:walo\w*\s+|wale\s+)?ko\s+(.+)$",
            lower,
        )
        meal_scan_str = rep_target_m.group(1) or rep_target_m.group(2) if rep_target_m else lower
        meal_val = None if wants_meal_clear else _extract_meal_code(meal_scan_str)

        if wants_seat_clear or seat_val or wants_meal_clear or meal_val:
            idxs, lbl = _select_target_indices(cl, rows, validate_fn)
            if idxs:
                if wants_seat_clear:
                    for i in idxs:
                        rows[i]["seat"] = None
                    actions_taken.append(f"Cleared seat for {lbl}")
                    clause_did_something = True
                elif seat_val:
                    for i in idxs:
                        rows[i]["seat"] = seat_val
                    actions_taken.append(f"Set seat={seat_val} for {lbl}")
                    clause_did_something = True

                if wants_meal_clear:
                    for i in idxs:
                        rows[i]["meal"] = None
                    actions_taken.append(f"Cleared meal for {lbl}")
                    clause_did_something = True
                elif meal_val:
                    for i in idxs:
                        rows[i]["meal"] = meal_val
                    actions_taken.append(f"Set meal={meal_val} for {lbl}")
                    clause_did_something = True

        if clause_did_something:
            continue

        # K. Final fallback: If clause looks like a raw passenger line ("Neha Verma 26 F SL") with no bulk keywords -> add!
        if not re.search(
            r"\b(?:sabko|sabka|sabhi|all|everyone|duplicates?|infants?|seniors?|ladies|females?|males?|sort|group|clear|hata\w*|delete|remove|auto\s*fix|row|rows)\b",
            lower,
        ):
            parsed = parse_line_fn(cl)
            if parsed:
                rows.append(parsed)
                actions_taken.append(f"Added passenger '{parsed['name']}'")

    enriched = enrich_fn(rows, source_summary="AI Bulk Command")
    reply = (
        f"Done! {' · '.join(actions_taken)}."
        if actions_taken
        else "Ye command clearly samajh nahi aayi — try karein: `50+ aur ladies ko LB de do`, `Rohit ko chhod kar sabko veg kar do`, `R K Srivastava ko male karo`, ya `surname wise group karo`."
    )
    return {
        **enriched,
        "reply": reply,
        "applied": bool(actions_taken),
    }
