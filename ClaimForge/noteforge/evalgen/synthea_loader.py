"""
Load Synthea FHIR bundles from tarballs and extract ground-truth condition codes.

Synthea emits SNOMED codes only; ICD-10 is approximated via a hand-curated
crosswalk for the conditions that appear in the 1M dataset. The build plan
explicitly calls this mapping "approximate" — don't claim clinical accuracy.
"""

from __future__ import annotations

import json
import tarfile
from datetime import date
from pathlib import Path
from typing import Iterator

# ---------------------------------------------------------------------------
# SNOMED → ICD-10-CM crosswalk (top Synthea conditions, curated from CMS maps)
# ---------------------------------------------------------------------------
SNOMED_TO_ICD10: dict[str, str] = {
    "444814009": "J01.90",      # Viral sinusitis
    "195662009": "J02.9",       # Acute viral pharyngitis
    "10509002":  "J20.9",       # Acute bronchitis
    "38341003":  "I10",         # Hypertension
    "40055000":  "J32.9",       # Chronic sinusitis
    "15777000":  "R73.09",      # Prediabetes
    "72892002":  "Z34.90",      # Normal pregnancy
    "43878008":  "J02.0",       # Streptococcal pharyngitis
    "65363002":  "H66.90",      # Otitis media
    "44465007":  "S93.401A",    # Sprain of ankle
    "185086009": "J44.1",       # COPD
    "75498004":  "J01.00",      # Acute bacterial sinusitis
    "162573006": "R91.1",       # Suspected lung cancer (solitary nodule)
    "195967001": "J45.909",     # Asthma, unspecified
    "230690007": "I63.9",       # Stroke
    "6738008":   "N97.9",       # Female infertility
    "44054006":  "E11.9",       # Type 2 diabetes
    "39848009":  "S14.3XXA",    # Whiplash injury to neck
    "254637007": "C34.90",      # Non-small cell lung cancer
    "65966004":  "S52.209A",    # Fracture of forearm
    "70704007":  "S63.601A",    # Sprain of wrist
    "446096008": "J30.89",      # Perennial allergic rhinitis
    "36971009":  "J32.9",       # Sinusitis
    "87433001":  "J43.9",       # Pulmonary emphysema
    "74400008":  "K37",         # Appendicitis
    "428251008": "Z87.39",      # History of appendectomy
    "58150001":  "S42.009A",    # Fracture of clavicle
    "62106007":  "S06.0X0A",    # Concussion without LOC
    "368581000119106": "E11.40",# Diabetic neuropathy
    "68496003":  "K63.5",       # Colonic polyp
    "127013003": "E11.22",      # Diabetic renal disease
    "47693006":  "K35.2",       # Ruptured appendix
    "26929004":  "G30.9",       # Alzheimer's disease
    "410429000": "I46.9",       # Cardiac arrest
    "429007001": "Z86.74",      # History of cardiac arrest
    "16114001":  "S82.899A",    # Fracture of ankle
    "284549007": "S61.419A",    # Laceration of hand
    "275272006": "S06.30XA",    # Traumatic brain damage
    "239873007": "M17.11",      # Osteoarthritis of knee
    "19169002":  "O03.9",       # Miscarriage in first trimester
    "53741008":  "I25.10",      # Coronary arteriosclerosis
    "84114007":  "I50.9",       # Heart failure
    "35489007":  "F32.9",       # Depressive disorder
    "73595000":  "N39.3",       # Stress urinary incontinence
    "162864005": "E66.9",       # Obesity
    "271737000": "D64.9",       # Anemia
    "367498001": "J30.1",       # Seasonal allergic rhinitis
    "87843001":  "K80.20",      # Cholelithiasis
    "359817006": "S72.009A",    # Closed fracture of hip
    "52824007":  "E78.00",      # Pure hypercholesterolaemia
    "302870006": "E78.1",       # Hypertriglyceridaemia
}


def _age(birth_date_str: str) -> int:
    try:
        bd = date.fromisoformat(birth_date_str[:10])
        today = date.today()
        return today.year - bd.year - ((today.month, today.day) < (bd.month, bd.day))
    except Exception:
        return 0


def _resources(bundle: dict) -> list[dict]:
    return [e["resource"] for e in bundle.get("entry", []) if "resource" in e]


def extract_conditions(bundle: dict) -> list[dict]:
    """Return ground-truth condition codes from a patient bundle."""
    results = []
    for r in _resources(bundle):
        if r.get("resourceType") != "Condition":
            continue
        codings = r.get("code", {}).get("coding", [])
        snomed_code = None
        display = None
        for coding in codings:
            sys = coding.get("system", "")
            if "snomed" in sys.lower():
                snomed_code = coding.get("code")
                display = coding.get("display", "")
                break
        if not snomed_code:
            continue
        results.append(
            {
                "snomed": snomed_code,
                "icd10": SNOMED_TO_ICD10.get(snomed_code),
                "display": display or snomed_code,
                "status": r.get("clinicalStatus", "unknown"),
                "onset": r.get("onsetDateTime", "")[:10],
            }
        )
    return results


def extract_patient_summary(bundle: dict) -> dict:
    """Extract demographics + conditions + meds + procedures for prompt building."""
    resources = _resources(bundle)

    patient: dict = {}
    conditions: list[dict] = []
    medications: list[str] = []
    procedures: list[str] = []

    for r in resources:
        rt = r.get("resourceType")

        if rt == "Patient":
            name_block = r.get("name", [{}])[0]
            patient = {
                "id": r.get("id", ""),
                "gender": r.get("gender", "unknown"),
                "age": _age(r.get("birthDate", "")),
            }

        elif rt == "Condition":
            codings = r.get("code", {}).get("coding", [])
            for coding in codings:
                if "snomed" in coding.get("system", "").lower():
                    snomed = coding.get("code", "")
                    conditions.append(
                        {
                            "snomed": snomed,
                            "icd10": SNOMED_TO_ICD10.get(snomed),
                            "display": coding.get("display", ""),
                            "status": r.get("clinicalStatus", "unknown"),
                            "onset": r.get("onsetDateTime", "")[:10],
                        }
                    )
                    break

        elif rt == "MedicationRequest":
            codings = r.get("medicationCodeableConcept", {}).get("coding", [])
            if codings:
                display = codings[0].get("display", "")
                if display:
                    medications.append(display)

        elif rt == "Procedure":
            codings = r.get("code", {}).get("coding", [])
            if codings:
                display = codings[0].get("display", "")
                if display and display not in procedures:
                    procedures.append(display)

    return {
        "patient": patient,
        "conditions": conditions,
        "medications": medications,
        "procedures": procedures[:6],
    }


def iter_bundles(synthea_dir: str | Path, max_patients: int = 200) -> Iterator[dict]:
    """
    Stream parsed FHIR bundles from sorted tarballs, stopping at max_patients.
    Skips bundles with no Condition resources.
    """
    synthea_dir = Path(synthea_dir)
    archives = sorted(synthea_dir.glob("*.tar.gz"))
    yielded = 0

    for archive in archives:
        if yielded >= max_patients:
            break
        with tarfile.open(archive, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.name.endswith(".json")]
            for member in members:
                if yielded >= max_patients:
                    break
                f = tf.extractfile(member)
                if f is None:
                    continue
                try:
                    bundle = json.load(f)
                except json.JSONDecodeError:
                    continue
                resources = _resources(bundle)
                has_conditions = any(
                    r.get("resourceType") == "Condition" for r in resources
                )
                if not has_conditions:
                    continue
                yield bundle
                yielded += 1
