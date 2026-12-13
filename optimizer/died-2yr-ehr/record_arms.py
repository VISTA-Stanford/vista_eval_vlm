"""Record arms: the same patient record cut down to one kind of data, from primary data up to the full record
(spec on the mount: planning/vista_eval_vlm/agent-input-ablation.md).

The arms stack (Phil 2026-12-13):

    primary                        machine or lab output: labs, vital signs, weight and height, lung function
                                   tables, echo measurements, plus the person table (birth year, sex)
    primary-actions                + clinical actions: drugs, procedures and orders, visits, imaging studies done,
                                   supplies billed (no treatment plans: drugs given, not intent; Phil 2026-12-13)
    primary-actions-observations   + observations: radiology report findings, gene panel / FISH results as
                                   printed, nursing flowsheets, physical exam sections, pathology gross descriptions

Never in any arm: notes.txt and note.parquet (whole notes), condition_occurrence (diagnosis codes), the registry
tables, the language-model summary. The full record (no arm) is the reference.

This module is the one place an arm is defined. scripts/build_arms.py writes the folders from it, agentic.py stages
and describes them from it, and the folder scan checks them against it. Text cut from notes is held in memory and
written only into the patient folders; nothing here prints a row or a word of a note.
"""

from __future__ import annotations

import re

#: Every arm, in ladder order, and the layers it stacks.
ARMS: dict[str, tuple[str, ...]] = {
    "primary": ("primary",),
    "primary-actions": ("primary", "actions"),
    "primary-actions-observations": ("primary", "actions", "observations"),
}
#: CT arms: a record arm's folder plus the patient's CT and a fixed viewer (arm 1b, Phil 2026-12-13). The record part
#: is the named arm's build, read from its folder; agentic.py stages the CT beside it.
CT_ARMS: dict[str, str] = {"primary-ct": "primary"}

# ----------------------------------------------------------------------------------------------------------------
# Tables. A table is either copied whole, or filtered by a SQL condition over its own columns (DuckDB). Where two
# layers both filter the same table, the arm keeps a row if any of its layers keeps it.
# ----------------------------------------------------------------------------------------------------------------

#: The lab table's own row kinds, as one SQL CASE over a measurement row (DuckDB). Gene results and the lab's
#: interpretive rows sit in the same table as plain lab values (inventory 2026-12-12); this sorts them apart.
_J = "(CASE WHEN json_valid(measurement_source_value) THEN json_extract_string(measurement_source_value, '$.{k}') END)"
_TXT = (f"upper(coalesce({_J.format(k='proc_name')}, '') || ' | ' || coalesce({_J.format(k='component_name')}, '') "
        f"|| ' | ' || coalesce({_J.format(k='flo_meas_name')}, '') || ' | ' || coalesce(measurement_concept_name, ''))")
_GENE_TEST = (r"\bSTAMP\b|MUTATION|REARRANGEMENT|NEXT.GENERATION SEQ|GENOMIC SEQ|\bNGS\b|\bFISH\b|EGFR (GENE|MUTATION)|KRAS|BRAF|"
              r"\bALK\b|ROS1|GENE ANALYSIS|VARIANT DETECTION")  # widened after the scan found EGFR results named "MUTATION 1"
#: Not a gene test though a gene pattern matches. No bare "GFR" here: it is inside "EGFR" and sent the EGFR panels
#: to the lab values (evaluator 2026-12-13); a kidney eGFR row never matches _GENE_TEST in the first place.
_NOT_GENE = r"GLOMER|FILTRATION|P.TASE|PHOSPHATASE|ALK PHOS|ALK/ACID|ALLERG|FOOD"
_ADMIN = (r"CASE #|CASE NUMBER|CASE ID|PDF RESULTS|UNSOLICITED|PERCENT TUMOR|TUMOR CELLULARITY|% TUMOR|BLOCK|DISCLAIMER|METHOD|REFERENCES|CLINICAL INDICATION|SPECIMEN|SOURCE|COMPLETE\?|"
          r"NEOPLASTIC CONTENT|REQUEST")
_INTERPRETIVE = (r"INTERPRET|CASE REPORT|CASE NOTE|DETERIORATION|CYTOLOG|SMEAR|PATHOLOG|COMMENT|IMPRESSION|"
                 r"CONCLUSION|DIAGNOSIS|AP CONVERSION|REFERRING PROVIDER|\bRPT\b|SPECIMEN SOURCE|(^|\| )SPECIMEN( \||$)|"
                 r"\bGRAVIDA\b|\bPARITY\b|RAD ONC|\bARIA\b|GLASGOW|\bGCS\b")
# GRAVIDA/PARITY: patient history typed in at a visit. RAD ONC / ARIA: radiation course records (plan, dose to date,
# course intent incl. metastatic or not), a treatment record with a staging call, not machine output (evaluator).
# GLASGOW / GCS: a nurse's coma-scale assessment charted as a flowsheet number (code review 2026-12-13).
MEASUREMENT_KIND = f"""CASE
  WHEN measurement_type_concept_name = 'EHR billing record' THEN
    -- first: a billed test is an order (an action) whatever it is named. Procedure-coded billing rows only: a row carrying a diagnosis (dx_name) is a diagnosis code, which no arm has
    CASE WHEN json_extract_string(measurement_source_value, '$.px_name') IS NOT NULL
          AND json_extract_string(measurement_source_value, '$.dx_name') IS NULL THEN 'billing' ELSE 'drop' END
  WHEN regexp_matches({_TXT}, '{_GENE_TEST}') AND NOT regexp_matches({_TXT}, '{_NOT_GENE}') THEN
    CASE WHEN regexp_matches({_TXT}, '{_ADMIN}|{_INTERPRETIVE}') OR coalesce(length(value_source_value), 0) = 0
         THEN 'drop' ELSE 'gene_result' END
  WHEN regexp_matches({_TXT}, '{_INTERPRETIVE}') THEN 'drop'
  WHEN regexp_matches({_TXT}, 'ECG|EKG') AND value_as_number IS NULL THEN 'drop'
  WHEN measurement_type_concept_name IN ('EHR', 'EHR Flowsheet') THEN 'value'
  ELSE 'drop'
END"""

#: Flowsheet fields that are narrative or someone's reading, not an observation (field-name inventory 2026-12-13).
_NARRATIVE = (r"REASON FOR (?:[A-Z]+ )?VISIT|CHIEF COMPLAINT|COMMUNICATION (?:DETAILS|REASON)|ADDITIONAL COMMUNICATION|HANDOFF|"
              r"HAND OFF|SBAR|ECG REPORT|RESULTS REVIEWED|\bCOMMENTS?\b|DIAGNOSIS|NOTES?\b|SUMMARY|\bHPI\b|"
              r"PRESENT ILLNESS|IMPRESSION|INTERPRET|ASSESSMENT SUMMARY|FAX")

#: layer -> {table: None (whole table) or a SQL condition}
LAYER_TABLES: dict[str, dict[str, str | None]] = {
    "primary": {
        "person": None,
        "measurement": f"({MEASUREMENT_KIND}) = 'value'",
    },
    "actions": {
        # procedure rows that carry a diagnosis (dx_name, ICD-CM) are diagnosis codes, which no arm has (evaluator).
        # No episode table: treatment plans name the first-treatment regimen and its intent (Phil 2026-12-13: keep
        # the drugs given, not the intent).
        "drug_exposure": None, "drug_era": None,
        "procedure_occurrence": "json_extract_string(procedure_source_value, '$.dx_name') IS NULL",
        "visit_occurrence": None, "visit_detail": None, "device_exposure": None, "observation_period": None,
        "image_occurrence": None,
        "measurement": f"({MEASUREMENT_KIND}) = 'billing'",
    },
    "observations": {
        # nursing flowsheets only: coded rows (smoking, visit codes) and the concept-0 rows that are not flowsheet
        # entries (allergy list, smoking start date) stay out; so do the narrative fields a clinician or nurse types
        # as reasoning or summary (reason for visit, handoff, an ECG read, test results reviewed: evaluator; default kept
        # 2026-12-13).
        "observation": ("observation_concept_id = 0 "
                        "AND json_extract_string(observation_source_value, '$.flo_meas_name') IS NOT NULL "
                        f"AND NOT regexp_matches(upper(json_extract_string(observation_source_value, '$.flo_meas_name')), "
                        f"'{_NARRATIVE}')"),
        "measurement": f"({MEASUREMENT_KIND}) = 'gene_result'",
    },
}

#: Columns dropped from a table in every arm: the imaging study's link to its report (the report is not here).
#: Race and ethnicity: in no arm's definition (default kept 2026-12-13); birth year and sex stay.
DROP_COLUMNS: dict[str, tuple[str, ...]] = {
    "image_occurrence": ("_note_id",),
    "person": ("race_concept_id", "race_source_value", "race_source_concept_id", "race_concept_name",
               "ethnicity_concept_id", "ethnicity_source_value", "ethnicity_source_concept_id", "ethnicity_concept_name"),
}

# ----------------------------------------------------------------------------------------------------------------
# Text cut from notes. Each cutter takes one note (order type, class, type, text) and returns the kept text or None.
# A note's cut text goes into the layer's file as one entry headed "===== <KIND> <note_id> | <date> =====".
# ----------------------------------------------------------------------------------------------------------------
_I = re.I


def _is_path(order_type: str, cls: str, ntype: str) -> bool:
    return order_type.upper() == "PATHOLOGY" or "pathology" in cls.lower() or "pathology" in ntype.lower()


def _is_rad(order_type: str, cls: str, ntype: str) -> bool:
    return order_type.upper() == "IMAGING" or "radiology" in cls.lower() or "radiology study" in ntype.lower()


def _is_clinician_note(order_type: str, cls: str, ntype: str) -> bool:
    return (cls.lower() in ("progress note", "consult note", "history and physical note")
            or ntype.lower() in ("progress notes", "consults", "h&p"))


def _hdr(label: str) -> re.Pattern:
    """A section header: the label at a line start (or after a run of spaces or a sentence end), optional colon."""
    return re.compile(r"(?:^|\n|\s{2,}|\.\s)" + label + r"\s*:?", _I)


PFT_INTERP = re.compile(r"\b(physician interpretation|interpretation|impression|conclusions?)\b\s*:?", _I)


def cut_pft(ot, cls, nt, tx):
    """Lung function report: the machine's table (predicted, lower limit, actual, % predicted) and technician
    notes, up to the physician's interpretation. A report with no interpretation marker is dropped (5 of 210 on
    TEST): without the marker the reading cannot be told apart from the table."""
    if ot.upper() != "PFT":
        return None
    m = PFT_INTERP.search(tx)
    return (tx[:m.start()].strip() or None) if m else None


ECHO_PAIR = re.compile(r"\b([A-Za-z][A-Za-z0-9/()'\- ]{0,30}?)\s*[:=]\s*(-?\d+(?:\.\d+)?)\s*"
                       r"(cm2|cm/s|cm|mm|ml/m2|ml|mmhg|m/s|ms|%|bpm|l/min|g/m2|g)?(?![A-Za-z0-9])", _I)


def cut_echo(ot, cls, nt, tx):
    """Echo report: only the measurements ("label: number unit"), one per line. The summary, interpretation and
    per-structure narrative are the cardiologist's reading and are dropped."""
    if ot.upper() != "ECHO":
        return None
    pairs = [f"{a.strip()}: {b}{(' ' + c) if c else ''}" for a, b, c in ECHO_PAIR.findall(tx)
             if not re.search(r"ICD|CPT|MRN|DOB|ACCT|AGE|HEIGHT|WEIGHT|BSA|DATE|TIME|STAGE|TARGET|\bMD\b|\bBP\b|"
                              r"SITE|MILD|MODERATE|SEVERE|NORMAL|IMPRESSION|TRACE|PREDICTED|DURATION|\bHR\b|METS|STRESS|"
                              r"PHONE|FAX|PAGER", a, _I)]
    return "\n".join(pairs) if len(pairs) >= 3 else None


RAD_FIND = _hdr(r"FINDINGS")
RAD_IMP = _hdr(r"IMPRESSION")


def cut_radiology(ot, cls, nt, tx):
    """Radiology report: the FINDINGS section only, when FINDINGS comes before IMPRESSION. History, indication,
    comparison and the impression are dropped; a report without both headers in that order is dropped."""
    if not _is_rad(ot, cls, nt):
        return None
    f, i = RAD_FIND.search(tx), RAD_IMP.search(tx)
    if not (f and i and f.start() < i.start()):
        return None
    return tx[f.end():i.start()].strip() or None


GENE_LINE = re.compile(
    r"POSITIVE FOR|NEGATIVE FOR|NOT DETECTED|NO (?:PATHOGENIC |REPORTABLE |CLINICALLY SIGNIFICANT )?"
    r"(?:MUTATIONS?|VARIANTS?|ALTERATIONS?|REARRANGEMENTS?|FUSIONS?)(?: (?:WERE |WAS |IS |ARE )?(?:DETECTED|IDENTIFIED))?"
    r"|REARRANGEMENT (?:IS |WAS )?(?:DETECTED|IDENTIFIED|PRESENT)|TUMOR MUTATION(?:AL)? BURDEN|MICROSATELLITE", _I)
#: Gene symbols are matched in capitals only ("met", "ret" are words); generic result words ignore case. No "variant":
#: it names histologic variants in diagnosis lines (code review 2026-12-13).
GENE_NAME = re.compile(r"\b(EGFR|KRAS|ALK|ROS1|BRAF|MET|RET|ERBB2|HER2|NTRK[123]?|PIK3CA|TP53|STK11|KEAP1|NRAS|TMB|MSI)\b"
                       r"|(?i:\b(?:MUTATIONS?|FUSIONS?|REARRANGEMENTS?)\b)")
GENE_DOC = re.compile(r"\bSTAMP\b|ACTIONABLE MUTATION|\bNGS\b|NEXT[- ]GENERATION|\bFISH\b|FOUNDATION ?ONE|GUARDANT|TEMPUS|"
                      r"CARIS|MOLECULAR|MUTATION ANALYSIS", _I)


def cut_gene(ot, cls, nt, tx):
    """Gene panel / FISH results as the report prints them: the result lines ("positive for <gene> <variant>",
    "negative for ...", "no mutations detected", FISH rearrangement detected or not, tumour mutation burden),
    from pathology and lab reports about a molecular test. Comment and interpretation paragraphs are dropped.
    "EGFR" next to a kidney value is not a gene line: a line must carry a result phrase, not just the gene name."""
    if not (_is_path(ot, cls, nt) or ot.upper() == "LAB") or not GENE_DOC.search(tx):
        return None
    keep = []
    for line in re.split(r"\n|(?<=\.)\s{2,}", tx):
        s = line.strip()
        if (0 < len(s) <= 300 and GENE_LINE.search(s) and GENE_NAME.search(s)
                and not re.search(r"glomerular|egfr\s*[<>=]?\s*\d", s, _I)
                # an interpretation or comment paragraph line is a pathologist's reading, not a result (spot check)
                and not re.search(r"INTERPRETATION|COMMENT|SIGNIFICANCE|SUGGEST|RECOMMEND|CONSISTENT WITH|UNCHANGED", s, _I)):
            keep.append(s)
    return "\n".join(dict.fromkeys(keep)) or None


EXAM = _hdr(r"(?:PHYSICAL EXAM(?:INATION)?|EXAM(?:INATION)?|PE)\b")
#: Where an exam section ends: the assessment or plan, or any data section clinicians put after the exam (labs,
#: imaging, results, medications, problem list) or a teaching attestation (spot check 2026-12-13: 11 of 25 exam cuts
#: ran on into labs and imaging when only Assessment/Plan ended them).
ASSESS = _hdr(r"(?:ASSESSMENT(?: AND PLAN| & PLAN)?|A/P|IMPRESSION AND PLAN|IMPRESSION|PLAN|LABS?|LABORATORY(?: DATA| "
              r"RESULTS| STUDIES)?|RESULTS|DATA(?: REVIEWED)?|STUDIES|IMAGING(?: STUDIES)?|RADIOLOGY(?: & IMAGING "
              r"STUDIES)?|PATHOLOGY|PET|PFTS?|MEDICATIONS?|CURRENT MEDICATIONS|PROBLEM LIST|ACTIVE PROBLEMS|"
              r"DIAGNOS[EI]S|FORMULATION|I (?:HAVE )?(?:PERSONALLY )?(?:SEEN|EXAMINED|REVIEWED)|TEACHING PHYSICIAN|"
              r"ATTESTATION|SELECTED LABS|PERTINENT (?:LABS|IMAGING|RESULTS|DATA)|COMPLETED ORDERS|ORDERS|ASA|"
              r"(?:IV |SCHEDULED |PRN |INPATIENT )?MEDS|LINES|SIGNIFICANT (?:LABS|ADDITIONAL STUDIES|STUDIES|IMAGING)|"
              r"RADIOGRAPHIC FINDINGS|OVERALL IMPRESSION|PRINCIPAL PROBLEM)\b")


def cut_exam(ot, cls, nt, tx):
    """Physical exam section of a progress, consult or H&P note: from the exam header to the next Assessment /
    Plan header. Not kept when no such header follows (the section would run into the clinician's reasoning)."""
    if not _is_clinician_note(ot, cls, nt):
        return None
    e = EXAM.search(tx)
    if not e:
        return None
    a = ASSESS.search(tx, e.end())
    kept = tx[e.end():a.start()].strip() if a else ""
    return kept if len(kept) >= 20 else None  # a bare header ("Findings:") is not an exam


GROSS = _hdr(r"GROSS DESCRIPTION")
#: Any section header that can follow a gross description in these reports (header inventory 2026-12-13).
PATH_NEXT = _hdr(r"(?:CYTOLOGIC DIAGNOSIS|(?:FINAL |ADDENDUM )?DIAGNOSIS(?: \(MICROSCOPIC\))?|DIAGNOSTIC COMMENTS?|"
                 r"COMMENTS?|MICROSCOPIC (?:DESCRIPTION|EXAMINATION)|ADDENDUM(?: [A-Z]+)?|IMMEDIATE EVALUATION|"
                 r"INTRAOPERATIVE [A-Z ]+|FROZEN SECTION[A-Z ]*|FISH DESCRIPTION|ANCILLARY STUDIES|CLINICAL HISTORY|"
                 r"CLINICAL INFORMATION|CLINICAL DIAGNOSIS|SPECIMEN(?: [A-Z]+)?|OPERATION|OPERATIVE FINDINGS|"
                 r"SUBMITTED ICD9 CODE|SOURCE DESCRIPTION|INTERPRETATION|SYNOPTIC [A-Z ]+|"
                 r"LABORATORY DATA|FLOW CYTOMETR[A-Z ]*|BONE MARROW (?:ASPIRATE|BIOPSY|DIFFERENTIAL)|ASPIRATE|PERIPHERAL (?:BLOOD|SMEAR)|"
                 r"ELECTRONICALLY SIGNED|I (?:HAVE )?(?:PERSONALLY|REVIEWED))")


def cut_gross(ot, cls, nt, tx):
    """Pathology gross description: from GROSS DESCRIPTION to the next section header. Dropped when no header
    follows (the gross would run on into diagnoses and comments)."""
    if not _is_path(ot, cls, nt):
        return None
    g = GROSS.search(tx)
    if not g:
        return None
    n = PATH_NEXT.search(tx, g.end())
    return (tx[g.end():n.start()].strip() or None) if n else None


#: layer -> [(file name, entry label, cutter, what the file holds, for the prompt)]
LAYER_TEXTS: dict[str, list[tuple[str, str, object, str]]] = {
    "primary": [
        ("pft_reports.txt", "PFT", cut_pft,
         "lung function test reports: the machine's table of measured values, without the physician's interpretation"),
        ("echo_measurements.txt", "ECHO", cut_echo,
         "echocardiogram measurements only (chamber sizes, flows, pressures), without the cardiologist's reading"),
    ],
    "actions": [],
    "observations": [
        ("radiology_findings.txt", "RADIOLOGY FINDINGS", cut_radiology,
         "the FINDINGS section of each radiology report, without the history, comparison or impression"),
        ("gene_results.txt", "GENE RESULTS", cut_gene,
         "gene panel and FISH result lines as the reports print them, without comments or interpretation"),
        ("exam_sections.txt", "PHYSICAL EXAM", cut_exam,
         "the physical exam section of clinicians' progress, consult and admission notes, without their assessment"),
        ("gross_descriptions.txt", "GROSS DESCRIPTION", cut_gross,
         "the gross description section of pathology reports, without the diagnosis or comments"),
    ],
}

#: What each table holds, for the prompt's folder list.
TABLE_WORDS = {
    "person": "birth year and sex",
    "measurement": "lab results and vital signs",  # plus what table_words adds per arm
    "drug_exposure": "drugs ordered or given", "drug_era": "spans of drug use",
    "procedure_occurrence": "procedures and orders", "visit_occurrence": "visits and admissions",
    "visit_detail": "parts of visits (units, transfers)", "device_exposure": "supplies billed",
    "episode": "treatment plans", "observation_period": "the span the record covers",
    "image_occurrence": "imaging studies done (one row per series; no reports)",
    "observation": "nursing flowsheet entries",
}

#: What the full record has that no arm has, named in every arm's prompt so the session does not hunt for it.
NEVER = ("full clinical notes (only the parts listed here)", "diagnosis codes", "cancer registry abstract",
         "treatment plans")


def base(arm: str) -> str:
    """The record arm whose folder this arm reads: itself, or a CT arm's record arm."""
    return CT_ARMS.get(arm, arm)


def layers(arm: str) -> tuple[str, ...]:
    if base(arm) not in ARMS:
        raise SystemExit(f"unknown record arm {arm!r}; one of {', '.join([*ARMS, *CT_ARMS])}")
    return ARMS[base(arm)]


def tables(arm: str) -> dict[str, list[str | None]]:
    """table -> the conditions of the layers that use it (None = whole table)."""
    out: dict[str, list[str | None]] = {}
    for layer in layers(arm):
        for t, cond in LAYER_TABLES[layer].items():
            out.setdefault(t, []).append(cond)
    return out


def table_condition(arm: str, table: str) -> str | None:
    """One SQL condition for a table in this arm, or None for the whole table."""
    conds = tables(arm)[table]
    return None if any(c is None for c in conds) else " OR ".join(f"({c})" for c in conds)


def table_words(arm: str, table: str) -> str:
    """What one table holds in this arm, for the prompt's folder list."""
    words = TABLE_WORDS[table]
    if table == "measurement":
        extra = [w for layer, w in (("actions", "tests billed"), ("observations", "gene test results"))
                 if layer in layers(arm)]
        words += "".join(f", {w}" for w in extra)
    return words


def texts(arm: str) -> list[tuple[str, str, object, str]]:
    return [x for layer in layers(arm) for x in LAYER_TEXTS[layer]]


def files(arm: str) -> frozenset[str]:
    """Every file an arm's patient folder may hold."""
    return frozenset({f"{t}.parquet" for t in tables(arm)} | {f for f, *_ in texts(arm)} | {"meta.json"})


def removed_words(arm: str) -> str:
    """What this arm leaves out, as one phrase for the prompt and the guide: "no A, no B, ..., and no Z"."""
    have = set(layers(arm))
    out = list(NEVER)
    if "actions" not in have:
        out.append("drugs, procedures, visits or other clinical actions")
    if "observations" not in have:
        out.append("radiology findings, gene results, nursing assessments, physical exams or pathology descriptions")
    return "no " + ", no ".join(out[:-1]) + ", and no " + out[-1]
