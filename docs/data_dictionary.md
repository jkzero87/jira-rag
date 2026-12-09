# Data dictionary — bronze / silver / gold

Built only from the live database (read-only, `information_schema.columns` + row
counts) and the repo's SQL: `sql/020_bronze.sql`, `sql/030_silver.sql`,
`sql/040_gold.sql`. Row counts measured on 2026-12-09. Column meanings come
from the SQL comments and the code that fills the tables; where neither makes
the meaning clear the cell says TBD.

The `jira` schema (`sql/001_schema.sql`: `jira.issues`, `jira.issue_chunks`) is
the retrieval layer, not part of the medallion layers, and is out of scope here.

## Bronze layer

Schema `bronze` (`sql/020_bronze.sql`). Raw Apache JIRA payloads, untouched by
downstream schemas; filled by `src/jira_rag/ingest_bronze.py`.

### bronze.jira_field_catalog — 215 rows

Source: JIRA REST `GET /rest/api/2/field` (not a database object).

| column | type | null | meaning |
|---|---|---|---|
| field_id | text | no | JIRA field identifier (the `id` from the `/field` endpoint); primary key |
| name | text | no | Display name of the field |
| custom | boolean | no | True for custom fields |
| schema_type | text | yes | Schema type of the field; null when the API returned no schema |
| fetched_at | timestamptz | no | When this catalog row was last fetched |

### bronze.jira_issue_raw — 61,909 rows

Source: JIRA REST search endpoint (`fields=*all`, `expand=changelog`); not a
database object.

| column | type | null | meaning |
|---|---|---|---|
| issue_key | text | no | JIRA issue key; primary key, upsert target |
| issue_id | bigint | no | JIRA numeric issue id |
| payload | jsonb | no | Full issue JSON from the search API, changelog included; truncated changelogs are refetched and replaced |
| fetched_at | timestamptz | no | When the payload was last upserted |

### bronze.ingest_run — 4 rows

Source: the ingest process itself (`src/jira_rag/ingest_bronze.py`); resumable
progress log.

| column | type | null | meaning |
|---|---|---|---|
| run_id | bigint | no | Surrogate key of the ingest run (bigserial) |
| started_at | timestamptz | no | When the run started |
| finished_at | timestamptz | yes | When the run ended; set only when status becomes `done` |
| jql | text | no | The JQL the run pages through |
| pages_done | integer | no | Complete pages committed, counted from startAt=0 |
| issues_done | integer | no | Issues ingested so far (startAt + size of last page) |
| status | text | no | `running`, `interrupted`, `failed` or `done` (CHECK) |
| retries | integer | no | HTTP retries made during the run |
| changelogs_refetched | integer | no | Truncated changelogs replaced by a full refetch |
| last_error | text | yes | Error message of a failed run (first 1000 chars); cleared on resume |

## Silver layer

Schema `silver` (`sql/030_silver.sql`). Clean grain, one row per issue, built
only from `bronze.jira_issue_raw`. Project rule: nothing is ever deleted;
rarities are kept and marked with boolean flags (`flag_*`), never excluded.

### silver.issue — 61,909 rows

Source: `bronze.jira_issue_raw`. One row per `issue_key`.

| column | type | null | meaning |
|---|---|---|---|
| issue_key | text | no | JIRA issue key; primary key, the clean grain |
| issue_id | bigint | no | JIRA numeric issue id |
| issue_type | text | no | Name of the issue type |
| is_subtask | boolean | no | True when the issue type is `Sub-task` |
| parent_key | text | yes | Parent issue key of a sub-task; null otherwise |
| status | text | no | Name of the status |
| resolution | text | yes | Name of the resolution; null when the issue has none |
| priority | text | no* | Name of the priority (`fields.priority.name`) |
| created_at_raw | text | no | `fields.created` verbatim, exactly as it comes in the bronze payload |
| created_at | timestamptz | no | `created_at_raw` cast to timestamptz; century restored when repaired |
| resolved_at | timestamptz | yes | `fields.resolutiondate` cast to timestamptz; null when unresolved |
| resolved_at_raw | text | yes | `fields.resolutiondate` verbatim from the bronze payload |
| updated_at | timestamptz | no | `fields.updated` cast to timestamptz |
| updated_at_raw | text | no | `fields.updated` verbatim from the bronze payload |
| date_fix_reason | text | yes | `century_fix` when any of the issue's dates was repaired; null when nothing was repaired |
| flag_century_repaired | boolean | no | Invalid-date flag: `fields.created` had a two-digit year (00YY read as 0010-0012 for 2010-2012); `created_at` adds 2000 years |
| flag_impossible_date | boolean | no | Invalid-date flag: true when a date had to be repaired (original value impossible), or on the repaired `created_at`: before 2010, after `resolved_at`, or after now() |
| flag_out_of_project | boolean | no | Issue type outside the project's own types (`IT Help`, `New JIRA Project`, `Blog - New Blog Request`) |
| flag_no_description | boolean | no | Description null or whitespace-only |

\* `silver.issue.priority` is declared nullable in the table, but the silver
build inserts `fields.priority->>'name'` without a null guard.

### silver.issue_component — 73,104 rows

Source: `bronze.jira_issue_raw` (`fields.components`). One row per
(`issue_key`, `component`) pair.

| column | type | null | meaning |
|---|---|---|---|
| issue_key | text | no | JIRA issue key; part of the primary key |
| component | text | no | Component name (`c->>'name'` from the components array); part of the primary key |

### silver.status_transition — 104,654 rows

Source: `bronze.jira_issue_raw` changelog histories. One row per changelog
item with `field = 'status'`.

| column | type | null | meaning |
|---|---|---|---|
| issue_key | text | no | JIRA issue key |
| changed_at | timestamptz | no | Timestamp of the history entry containing the change |
| from_status | text | no | Status before the change (`fromString`) |
| to_status | text | no | Status after the change (`toString`) |

### silver.field_catalog — 215 rows

Source: `bronze.jira_field_catalog`. Copy of it plus `is_automatic`.

| column | type | null | meaning |
|---|---|---|---|
| field_id | text | no | JIRA field identifier; primary key |
| name | text | no | Display name of the field |
| custom | boolean | no | True for custom fields |
| schema_type | text | yes | Schema type of the field; null when absent |
| fetched_at | timestamptz | no | When the catalog row was fetched |
| is_automatic | boolean | no | True ONLY for the system-maintained field names in the project metric definitions: `Rank`, `Global Rank`, `Rank (Obsolete)`, `Attachment count`, `Last public comment date` |

## Gold layer

Schema `gold` (`sql/040_gold.sql`). Published metrics computed on top of
`silver`; reads only silver, writes only gold. Nothing is deleted from lower
layers. Metric definitions: `docs/metric_definitions.md`.

### gold.issue_timing — 61,909 rows

Source: `silver.issue` + `silver.status_transition`. One row per
`silver.issue`.

| column | type | null | meaning |
|---|---|---|---|
| issue_key | text | no | JIRA issue key; primary key |
| is_subtask | boolean | no | Copied from `silver.issue` |
| is_closed | boolean | no | Status `Resolved` or `Closed` |
| is_delivered | boolean | no | Closed with resolution `Fixed`, `Done` or `Implemented` |
| is_ambiguous | boolean | no | Closed with resolution `Resolved` — the ambiguous "Resolved" rows: work not stated |
| created_at | timestamptz | no | Copied from `silver.issue` |
| first_done_at | timestamptz | yes | First transition to `Resolved` or `Closed`; null when never done |
| first_started_at | timestamptz | yes | First transition to `In Progress`; null when never started |
| started_before_done | boolean | yes | True when started before first done; null without `first_done_at` |
| lead_days | double precision | yes | Days from `created_at` to `first_done_at`; null when never done |
| cycle_days | double precision | yes | Days from `first_started_at` to `first_done_at`, when started before done; null otherwise |
| queue_days | double precision | yes | `lead_days - cycle_days`; null otherwise |
| flag_impossible_date | boolean | no | Copied from `silver.issue` |
| date_fix_reason | text | yes | `century_fix` when an impossible original date was repaired; null when there is no fix |
| flag_out_of_project | boolean | no | Copied from `silver.issue` |

### gold.metric — 20 rows

Source: `gold.issue_timing`. One row per published number, with its
denominator and every exclusion. 10 metrics × 2 scopes = 20 rows.

| column | type | null | meaning |
|---|---|---|---|
| metric | text | no | Metric name; part of the primary key. Counts: `closed_count`, `delivered_count`, `ambiguous_count`, `closed_share`, `delivered_share`, `delivered_of_closed`; time medians: `lead_time_median`, `cycle_time_median`, `queue_time_median`, `lead_time_median_never_started` |
| scope | text | no | `all` or `non_subtask` (CHECK); part of the primary key |
| value | double precision | yes | The published number; null when undefined (e.g. `delivered_of_closed` with no closed issues) |
| unit | text | no | `issues`, `percent` or `days` |
| n_included | integer | no | Issues the value is computed over (for `delivered_of_closed` it is closed_count) |
| n_excl_out_of_project | integer | no | Excluded by `flag_out_of_project` |
| n_excl_impossible_date | integer | no | Excluded as impossible dates that were not repaired (`flag_impossible_date` with `date_fix_reason` null); 0 for the count metrics |
| n_excl_not_applicable | integer | no | Excluded because the metric does not apply (e.g. never done, never started before done); 0 for the count metrics |
| note | text | yes | Free-text explanation of the metric and its denominator |

## TBD columns

None: every column of the nine tables has a meaning traceable to the SQL
comments or the filling code.