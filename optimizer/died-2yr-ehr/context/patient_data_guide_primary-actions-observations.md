# Where things are in this record

One patient's record, cut 7 days before their first cancer treatment. This is **part of the record only**: it holds
what machines and labs produced, the clinical actions taken (drugs, procedures, visits, tests ordered) and what clinicians and nurses observed and wrote down as description. It has no full clinical notes (only the parts listed here), no diagnosis codes, no cancer registry abstract, and no treatment plans. Those were removed on purpose; do not look for them.

Files are read-only; a file with nothing for this patient is absent. Query parquet with duckdb or pandas
(`duckdb.sql("select ... from 'record/measurement.parquet'")`); select the columns you need, never `select *` on a
wide table. Every `<x>_concept_id` has its name beside it as `<x>_concept_name`; read the names.
`..._source_value` columns are JSON text (`json_extract_string(col, '$.key')`).

Dates are shifted for privacy by one offset per patient: intervals inside the record are exact, a calendar date is
right to within about a month.

## The files

- `device_exposure.parquet`: devices and supplies used or billed.
- `drug_era.parquet`: spans of continuous use of each drug ingredient.
- `drug_exposure.parquet`: drugs ordered or given at this centre (`drug_concept_name`, start and end dates).
- `image_occurrence.parquet`: imaging studies done: one row per series, many per scan. Modality in `modality_source_value` JSON `$.modality`, upper case (`CT`, `PT` = PET, `MR`, `CR`/`DX` = x-ray; `SR`, `PR`, `KO`, `OT` are not images); `_study_description`, `image_occurrence_date`. There are no images and no reports here, only that a study was done.
- `measurement.parquet`: lab results and vital signs. `measurement_type_concept_name` says the source: `EHR` (lab results and the vitals taken at each visit) or `EHR Flowsheet` (nursing and monitor flowsheets, about 3 in 4 rows, including monitor readings taken during earlier procedures). Read `measurement_concept_name`, `value_as_number`, `unit_concept_name`, `range_low`/`range_high` and the date. The source JSON names the test as the lab printed it (`$.component_name`, `$.proc_name`) or the flowsheet row (`$.flo_meas_name`). rows with `measurement_type_concept_name` = `EHR billing record` are tests billed: the test is named in `measurement_source_value` JSON `$.px_name`; they carry no result. rows whose source JSON names a gene test (a mutation panel, FISH, EGFR, KRAS, ALK and similar) carry the result as printed in `value_source_value`.
- `observation.parquet`: nursing flowsheet entries (assessments, scores, devices, intake and output). The entry's name is in `observation_source_value` JSON `$.flo_meas_name`; the value is in `value_as_string` (about 8 in 10 rows) or `value_as_number`.
- `observation_period.parquet`: the span of dates this record covers. It does not say when the patient was seen.
- `person.parquet`: birth year (`year_of_birth`) and sex (`gender_concept_name`).
- `procedure_occurrence.parquet`: procedures and orders (`procedure_concept_name`; about 4 in 10 rows have concept 0: read `procedure_source_value`).
- `visit_detail.parquet`: parts of a visit (units, transfers).
- `visit_occurrence.parquet`: visits, admissions and emergency visits (`visit_concept_name`, start and end dates).
- `echo_measurements.txt`: echocardiogram measurements only, one `label: number unit` per line. The summary and the cardiologist's reading are removed; labels are as the machine wrote them.
- `exam_sections.txt`: the physical exam section of clinicians' progress, consult and admission notes, from the exam header to the next assessment or plan header. The rest of the note is removed; notes without that layout are left out.
- `gene_results.txt`: gene panel and FISH result lines as the pathology and lab reports print them (positive or negative for a gene or variant, no mutation detected, rearrangement detected or not). Comments and interpretation are removed. Absence of this file means no such line was found, not that a test was negative.
- `gross_descriptions.txt`: the gross description section of pathology reports (what the specimen looked like before the microscope). The diagnosis and comments are removed; reports without a clear section ending are left out.
- `pft_reports.txt`: lung function test reports, cut to the machine's table (measured value, predicted, lower limit, % predicted) and any technician comments. The physician's interpretation is removed.
- `radiology_findings.txt`: the FINDINGS section of radiology reports, as the radiologist described the images. History, comparison and the impression are removed. Reports not written with a FINDINGS section before an IMPRESSION section are left out (about 4 in 10).
- `meta.json`: the patient's opaque id and the cutoff date.

## Formats that mislead

- Body weight is stored in **ounces** (`unit_concept_name` = ounce); divide by 16 for pounds. Height is in inches.
- Body temperature: rows with no unit are Celsius; the unit shown as `Farad` is a mislabel for Fahrenheit.
- Units are missing on about 1 in 5 numeric rows; check the unit, and the reference range, before comparing values.
- The same vital can appear twice, from the visit vitals and from a flowsheet, on the same day.
- A lab named "EGFR" with a value in mL/min is kidney function (estimated glomerular filtration rate), not the gene.
- A drug in `drug_exposure` was ordered or given at this centre; care given elsewhere often leaves nothing here.
- An order is not a result: a test billed or a study in `image_occurrence` says the test was done, not what it showed.
- Text in the observation files is description written by people: it can include negations ("no ..."),
  templates and text copied forward from an earlier note. Read the sentence, not just a word.
- No record of something is not proof it never happened: care elsewhere often leaves nothing here, and a patient
  referred in shortly before treatment may have little here at all.

The text files (`.txt`) hold one entry per report, oldest first, each starting
`===== <KIND> <note_id> | <date> =====`. Grep them; a long record can be large.
