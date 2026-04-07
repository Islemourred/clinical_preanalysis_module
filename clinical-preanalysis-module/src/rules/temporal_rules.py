import re
from datetime import date, datetime
from typing import List, Dict, Optional
from loguru import logger


def extract_dates_from_text(text: str) -> List[Dict]:
    """
    Extract date mentions from clinical text using regex patterns.
    Handles formats: YYYY-MM-DD, MM/DD/YYYY, "in 2018", "January 2020", etc.
    """
    dates_found = []

    # Pattern 1: YYYY-MM-DD or YYYY/MM/DD
    for match in re.finditer(r'(\d{4})[-/](\d{1,2})[-/](\d{1,2})', text):
        try:
            d = date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
            dates_found.append({"date": d, "raw": match.group(0), "type": "full_date"})
        except ValueError:
            pass

    # Pattern 2: MM/DD/YYYY
    for match in re.finditer(r'(\d{1,2})/(\d{1,2})/(\d{4})', text):
        try:
            d = date(int(match.group(3)), int(match.group(1)), int(match.group(2)))
            dates_found.append({"date": d, "raw": match.group(0), "type": "full_date"})
        except ValueError:
            pass

    # Pattern 3: Standalone year "in 2018", "since 2015"
    for match in re.finditer(r'(?:in|since|during|year)\s+(\d{4})', text, re.IGNORECASE):
        year = int(match.group(1))
        if 1900 <= year <= 2030:
            d = date(year, 1, 1)
            dates_found.append({"date": d, "raw": match.group(0), "type": "year_only"})

    # Pattern 4: Just a 4-digit year in context of medical events
    for match in re.finditer(r'(?:surgery|procedure|operation|diagnosed|treatment|admitted)\s+(?:in\s+)?(\d{4})', text, re.IGNORECASE):
        year = int(match.group(1))
        if 1900 <= year <= 2030:
            d = date(year, 1, 1)
            dates_found.append({"date": d, "raw": match.group(0), "type": "event_year"})

    return dates_found


def check_temporal_rules(patient: Dict, raw_text: str, visit_date: str) -> List[Dict]:
    """
    Phase 4.2: Temporal/Chronological Inconsistency Detection.
    
    Detects illogical timelines in clinical records:
    - Medical events happening before patient's date of birth
    - Future dates in medical history
    - Impossible age-event combinations
    
    Args:
        patient: Dict with 'dob' (date of birth), 'age' keys.
        raw_text: The original clinical note text.
        visit_date: The date of the clinical visit (ISO format string).
        
    Returns:
        List of ValidationFlag dicts.
    """
    flags = []
    
    # Parse dates
    dob = None
    if patient.get("dob"):
        try:
            if isinstance(patient["dob"], str):
                dob = datetime.strptime(patient["dob"], "%Y-%m-%d").date()
            else:
                dob = patient["dob"]
        except (ValueError, TypeError):
            pass

    try:
        if isinstance(visit_date, str):
            v_date = datetime.strptime(visit_date, "%Y-%m-%d").date()
        else:
            v_date = visit_date
    except (ValueError, TypeError):
        v_date = date.today()

    # Extract all dates mentioned in the clinical text
    text_dates = extract_dates_from_text(raw_text)

    for td in text_dates:
        event_date = td["date"]

        # Rule 1: Event date BEFORE date of birth
        if dob and event_date < dob:
            flags.append({
                "flag_type": "TEMPORAL",
                "description": (
                    f"Temporal contradiction: Medical event '{td['raw']}' "
                    f"(parsed as {event_date}) occurred BEFORE patient's date of birth ({dob})."
                ),
                "severity": "CRITICAL",
                "entity": td["raw"],
                "rule": "EVENT_BEFORE_BIRTH"
            })

        # Rule 2: Event date in the FUTURE (relative to visit date)
        if event_date > v_date:
            flags.append({
                "flag_type": "TEMPORAL",
                "description": (
                    f"Temporal contradiction: Medical event '{td['raw']}' "
                    f"(parsed as {event_date}) is in the FUTURE relative to visit date ({v_date})."
                ),
                "severity": "WARNING",
                "entity": td["raw"],
                "rule": "FUTURE_EVENT"
            })

        # Rule 3: Event implies age that doesn't match recorded age
        if dob:
            age_at_event = (event_date - dob).days // 365
            if age_at_event < 0:
                # Already caught by Rule 1
                pass
            elif age_at_event > 150:
                flags.append({
                    "flag_type": "TEMPORAL",
                    "description": (
                        f"Temporal contradiction: Event '{td['raw']}' implies "
                        f"patient was {age_at_event} years old, which is biologically impossible."
                    ),
                    "severity": "CRITICAL",
                    "entity": td["raw"],
                    "rule": "IMPOSSIBLE_AGE"
                })

    if flags:
        logger.warning(f"Temporal rules: {len(flags)} contradictions found.")
    else:
        logger.info("Temporal rules: No contradictions found.")

    return flags
