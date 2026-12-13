# Where things are in this record

One patient's record, cut 7 days before their first cancer treatment. This is **part of the record only**: it holds
what machines and labs produced, and one chest CT image. It has no full clinical notes (only the parts listed here), no diagnosis codes, no cancer registry abstract, no treatment plans, no drugs, procedures, visits or other clinical actions, and no radiology findings, gene results, nursing assessments, physical exams or pathology descriptions. Those were removed on purpose; do not look for them.

Files are read-only; a file with nothing for this patient is absent. Query parquet with duckdb or pandas
(`duckdb.sql("select ... from 'record/measurement.parquet'")`); select the columns you need, never `select *` on a
wide table. Every `<x>_concept_id` has its name beside it as `<x>_concept_name`; read the names.
`..._source_value` columns are JSON text (`json_extract_string(col, '$.key')`).

Dates are shifted for privacy by one offset per patient: intervals inside the record are exact, a calendar date is
right to within about a month.

## The files

- `measurement.parquet`: lab results and vital signs. `measurement_type_concept_name` says the source: `EHR` (lab results and the vitals taken at each visit) or `EHR Flowsheet` (nursing and monitor flowsheets, about 3 in 4 rows, including monitor readings taken during earlier procedures). Read `measurement_concept_name`, `value_as_number`, `unit_concept_name`, `range_low`/`range_high` and the date. The source JSON names the test as the lab printed it (`$.component_name`, `$.proc_name`) or the flowsheet row (`$.flo_meas_name`).
- `person.parquet`: birth year (`year_of_birth`) and sex (`gender_concept_name`).
- `echo_measurements.txt`: echocardiogram measurements only, one `label: number unit` per line. The summary and the cardiologist's reading are removed; labels are as the machine wrote them.
- `pft_reports.txt`: lung function test reports, cut to the machine's table (measured value, predicted, lower limit, % predicted) and any technician comments. The physician's interpretation is removed.
- `meta.json`: the patient's opaque id and the cutoff date.
- `../ct/` (beside the record folder, not inside it): the patient's last chest CT on or before the cutoff, as the scanner produced it. `ct.npz` holds one array, `hu` (Hounsfield units, int16, axes x, y, z); `meta.json` gives the voxel spacing in mm and the orientation (RAS: x grows toward the patient's right, y anterior, z superior). There is no radiology report. `python3 -B ../tools/view_ct.py --help` renders slices as a PNG grid you open with the Read tool; keep a grid to about 16 tiles.

## Formats that mislead

- Body weight is stored in **ounces** (`unit_concept_name` = ounce); divide by 16 for pounds. Height is in inches.
- Body temperature: rows with no unit are Celsius; the unit shown as `Farad` is a mislabel for Fahrenheit.
- Units are missing on about 1 in 5 numeric rows; check the unit, and the reference range, before comparing values.
- The same vital can appear twice, from the visit vitals and from a flowsheet, on the same day.
- A lab named "EGFR" with a value in mL/min is kidney function (estimated glomerular filtration rate), not the gene.
- No record of something is not proof it never happened: care elsewhere often leaves nothing here, and a patient
  referred in shortly before treatment may have little here at all.

The text files (`.txt`) hold one entry per report, oldest first, each starting
`===== <KIND> <note_id> | <date> =====`. Grep them; a long record can be large.
