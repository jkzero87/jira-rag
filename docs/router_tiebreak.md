# Issue router: 27B tie-breaker pilot (experiment 6)

Generated from scratch/tiebreak/ on 2026-11-28; all selection on the 2023 validation slice.

## Pilot v1

# Router tie-break pilot (27B among router top-5)

Router: combined 0.75 x LR + 0.25 x kNN(k=10). t90 = 0.70. Validation issues below t90: 3508/4733; sample n = 200 (default_rng(42)).

## a) Ceiling

A true final component is among the 5 candidates in 189/200 issues (94.5%).

## b) Top-1

Invalid outputs count as wrong.

| system | all 200 | truth in top-5 (189) |
|---|---|---|
| router | 141 (70.5%) | 141 (74.6%) |
| 27B off | 137 (68.5%) | 137 (72.5%) |
| 27B on | 144 (72.0%) | 144 (76.2%) |

## c) Invalid outputs

| mode | invalid | finish_reason=length |
|---|---|---|
| off | 0/200 | 0 |
| on | 0/200 | 0 |

## d) Time and tokens per issue

| mode | wall median (s) | wall p90 (s) | prompt_n median | prompt_n p90 | predicted_n median | predicted_n p90 |
|---|---|---|---|---|---|---|
| off | 1.16 | 1.30 | 421 | 540 | 7 | 8 |
| on | 6.63 | 12.55 | 419 | 538 | 283 | 593 |

Projection with median wall time (sequential, --parallel 1): validation below t90 = 3508 issues, test below t90 = 11309 issues.

| mode | validation (h) | test (h) |
|---|---|---|
| off | 1.1 | 3.6 |
| on | 6.5 | 20.8 |

## e) Rare components in the sample

| component | n | router | 27B off | 27B on |
|---|---|---|---|---|
| Declarative Pipelines | 0 | — | — | — |
| Pandas API on Spark | 15 | 14 | 15 | 15 |
| Optimizer | 0 | — | — | — |
| Connect | 64 | 45 | 41 | 45 |
| Spark Core | 30 | 20 | 17 | 16 |
| Graph | 0 | — | — | — |

## f) Examples where the 27B changed the router's answer

Mode off: 63 changed answers; 27B right in 31, router was right in 35. First 10 in sample order:

| key | truth | router | 27B | 27B right |
|---|---|---|---|---|
| SPARK-41927 | Connect, PySpark | Connect | PySpark | yes |
| SPARK-41943 | Spark Core | Java API | Spark Core | yes |
| SPARK-41980 | Connect, Tests | Connect | PySpark | no |
| SPARK-42058 | Spark Core | Spark Core | SQL | no |
| SPARK-42086 | SQL, Tests | SQL | Tests | yes |
| SPARK-42197 | Connect | Spark Core | PySpark | no |
| SPARK-42198 | PySpark | SQL | Input/Output | no |
| SPARK-42307 | SQL | SQL | Spark Core | no |
| SPARK-42330 | SQL | SQL | Spark Core | no |
| SPARK-42363 | Connect | Connect | PySpark | no |

Mode on: 66 changed answers; 27B right in 36, router was right in 33. First 10 in sample order:

| key | truth | router | 27B | 27B right |
|---|---|---|---|---|
| SPARK-41890 | Spark Core, SQL, Web UI | Spark Core | Web UI | yes |
| SPARK-41927 | Connect, PySpark | Connect | ML | no |
| SPARK-41943 | Spark Core | Java API | Spark Core | yes |
| SPARK-42058 | Spark Core | Spark Core | SQL | no |
| SPARK-42086 | SQL, Tests | SQL | Tests | yes |
| SPARK-42197 | Connect | Spark Core | Connect | yes |
| SPARK-42198 | PySpark | SQL | Input/Output | no |
| SPARK-42363 | Connect | Connect | PySpark | no |
| SPARK-42365 | Pandas API on Spark, Tests | PySpark | Pandas API on Spark | yes |
| SPARK-42429 | Build | Tests | Build | yes |

## Cached analysis

# Router tie-break pilot -- analysis (200 issues, cached responses)

Router: combined 0.75 x LR + 0.25 x kNN(k=10), t90 = 0.70. Invalid 27B outputs count as wrong.

## 1) Paired test: 27B vs router (exact two-sided McNemar)

| comparison | both right | only 27B (b) | only router (c) | both wrong | b+c | McNemar p |
|---|---|---|---|---|---|---|
| 27B OFF vs router | 117 | 20 | 24 | 39 | 44 | 0.6516 |
| 27B ON vs router | 122 | 22 | 19 | 37 | 41 | 0.7552 |

## 2) Change patterns (27B pick != router pick), top 15 by n

### mode off (63 issues changed)

| router pick | 27B pick | n | 27B right | router right |
|---|---|---|---|---|
| SQL | Spark Core | 7 | 2 | 5 |
| Connect | PySpark | 6 | 3 | 6 |
| Connect | SQL | 4 | 1 | 4 |
| SQL | Connect | 3 | 3 | 0 |
| SQL | Input/Output | 3 | 0 | 2 |
| Connect | Spark Core | 2 | 0 | 2 |
| PySpark | Documentation | 2 | 1 | 2 |
| SQL | Build | 2 | 1 | 0 |
| Spark Core | Connect | 2 | 2 | 0 |
| Spark Core | SQL | 2 | 1 | 1 |
| Spark Core | Scheduler | 2 | 0 | 2 |
| Spark Core | Shuffle | 2 | 0 | 2 |
| Tests | Project Infra | 2 | 1 | 0 |
| Build | Connect | 1 | 1 | 0 |
| Connect | Build | 1 | 0 | 1 |

### mode on (66 issues changed)

| router pick | 27B pick | n | 27B right | router right |
|---|---|---|---|---|
| SQL | Spark Core | 6 | 2 | 3 |
| Connect | PySpark | 4 | 2 | 4 |
| Connect | SQL | 4 | 2 | 4 |
| SQL | Connect | 4 | 4 | 1 |
| PySpark | Documentation | 3 | 2 | 3 |
| SQL | Input/Output | 3 | 0 | 1 |
| Spark Core | Connect | 3 | 3 | 0 |
| PySpark | Connect | 2 | 1 | 0 |
| Spark Core | Scheduler | 2 | 0 | 2 |
| Spark Core | Shuffle | 2 | 0 | 2 |
| Spark Core | Web UI | 2 | 1 | 2 |
| Tests | Build | 2 | 1 | 0 |
| Tests | Project Infra | 2 | 1 | 0 |
| Build | Connect | 1 | 1 | 0 |
| Build | Documentation | 1 | 1 | 0 |

## 3) Agreement rule

final = 27B pick when OFF and ON agree and the pick differs from the router; otherwise router pick.

- Router top-1: 141/200 (70.5%)
- Agreement rule top-1: 142/200 (71.0%)
- Issues where the rule changed the answer: 51/200

## 4) Empty descriptions (data/spark_components.json)

### router top-1 pick has an empty description

| empty top-1 desc | n | router top-1 | 27B OFF top-1 | 27B ON top-1 |
|---|---|---|---|---|
| yes | 82 | 68 | 61 | 62 |
| no | 118 | 73 | 76 | 82 |

### all true components have empty descriptions

| all truth empty | n | router top-1 | 27B OFF top-1 | 27B ON top-1 |
|---|---|---|---|---|
| yes | 85 | 54 | 55 | 56 |
| no | 115 | 87 | 82 | 88 |

## Pilot v2

# Router tie-break pilot v2 (as-of descriptions, 8 titles)

Router: combined 0.75 x LR + 0.25 x kNN(k=10), t90 = 0.70. Sample 1 = scratch/tiebreak/sample.json (default_rng(42)); sample 2 = scratch/tiebreak/sample2.json (default_rng(43), disjoint). Invalid 27B outputs count as wrong.

Invalid on_v2 outputs: sample 1 0/200, sample 2 0/200.

## a) Sample 1

Ceiling (truth in top-5): 189/200.

| system | top-1 |
|---|---|
| router | 141 (70.5%) |
| 27B on | 144 (72.0%) |
| 27B on_v2 | 140 (70.0%) |

| comparison | both right | only first (b) | only second (c) | both wrong | b+c | McNemar p |
|---|---|---|---|---|---|---|
| on_v2 vs router | 119 | 21 | 22 | 38 | 43 | 1 |
| on_v2 vs on | 134 | 6 | 10 | 50 | 16 | 0.4545 |

## b) Sample 2

Ceiling (truth in top-5): 189/200 (94.5%).

| system | top-1 |
|---|---|
| router | 141 (70.5%) |
| 27B on_v2 | 130 (65.0%) |

| comparison | both right | only first (b) | only second (c) | both wrong | b+c | McNemar p |
|---|---|---|---|---|---|---|
| on_v2 vs router | 112 | 18 | 29 | 41 | 47 | 0.1439 |

## c) Router pick has an EMPTY JIRA description (data/spark_components.json)

### Sample 1

| empty router-pick desc | n | router | 27B off | 27B on | 27B on_v2 |
|---|---|---|---|---|---|
| yes | 82 | 68 | 61 | 62 | 65 |
| no | 118 | 73 | 76 | 82 | 75 |

### Sample 2

| empty router-pick desc | n | router | 27B on_v2 |
|---|---|---|---|
| yes | 71 | 59 | 51 |
| no | 129 | 82 | 79 |

## d) Change patterns (router pick -> on_v2 pick), top 10 by n

### Sample 1 (68 issues changed)

| router pick | on_v2 pick | n | 27B right | router right |
|---|---|---|---|---|
| SQL | Spark Core | 5 | 2 | 3 |
| SQL | Connect | 4 | 4 | 0 |
| SQL | Input/Output | 4 | 0 | 2 |
| Build | Project Infra | 3 | 0 | 2 |
| Connect | PySpark | 3 | 1 | 3 |
| Connect | SQL | 3 | 2 | 3 |
| PySpark | Documentation | 3 | 2 | 3 |
| SQL | Tests | 3 | 3 | 2 |
| Spark Core | Connect | 3 | 3 | 0 |
| PySpark | Connect | 2 | 0 | 0 |

### Sample 2 (79 issues changed)

| router pick | on_v2 pick | n | 27B right | router right |
|---|---|---|---|---|
| SQL | Spark Core | 7 | 2 | 3 |
| Connect | SQL | 5 | 4 | 5 |
| Build | Project Infra | 4 | 1 | 2 |
| Connect | Pandas API on Spark | 4 | 3 | 4 |
| PySpark | Tests | 4 | 2 | 2 |
| PySpark | Connect | 3 | 2 | 3 |
| PySpark | Pandas API on Spark | 3 | 2 | 1 |
| PySpark | Project Infra | 3 | 1 | 2 |
| SQL | Connect | 3 | 3 | 1 |
| SQL | Input/Output | 3 | 0 | 0 |

## e) on_v2 time and tokens per issue

| sample | n | wall median (s) | wall p90 (s) | prompt_n median | prompt_n p90 | predicted_n median | predicted_n p90 | finish=length |
|---|---|---|---|---|---|---|---|---|
| 1 | 200 | 8.27 | 16.62 | 891 | 1071 | 356 | 775 | 0 |
| 2 | 200 | 8.68 | 16.98 | 898 | 1252 | 379 | 792 | 0 |
| 1+2 | 400 | 8.47 | 16.77 | 892 | 1156 | 363 | 790 | 0 |
