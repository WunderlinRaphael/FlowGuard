# MS3 test result

Test segment 2026-06-15 to 2026-10-01, scored once.

## Provenance

- Date (UTC): 2026-12-01
- Champion: flowguard-water-level version 7 (alias champion), run 038e7aebc85d4e4bb890fe80a1a55e4b
- Training run: git commit 80e3541266308644ef74c7fe28756623a3cdc862, feature version v1, feature table built 2026-11-30T11:49:57Z
- Training run, newest fetched data: {"bafu": "2026-11-30T11:42:00Z", "weather": "2026-11-30T11:42:23Z"}
- Manifest of the training run (_manifest.json): {'feature_version': 'v1', 'built_at': '2026-11-30T11:49:57Z', 'code_version': '8082a4e19dea9021b1cdc7aff1bb6c0998c7e287', 'newest_fetched_at': {'bafu': '2026-11-30T11:42:00Z', 'weather': '2026-11-30T11:42:23Z'}}
- Manifest at scoring time: {'feature_version': 'v1', 'built_at': '2026-12-01T02:19:34Z', 'code_version': '80e3541266308644ef74c7fe28756623a3cdc862', 'newest_fetched_at': {'bafu': '2026-12-01T02:14:42Z', 'weather': '2026-12-01T02:15:18Z'}}
- Code: git commit 9bac3fdd145a3fcdc8e6df65340bac04fb8f7e7b, tree dirty: False
- Store: gs://flowguard-hs26-data

## Success criterion (docs/evaluation.md)

- **Primary check, every station:** the overall MAE in cm and its ratio to persistence (prediction for t+24h = W at t) are always reported. The model has to beat persistence at every station.
- **Andermatt (2087):** additionally an overall MAE of at most 3 cm.
- **Seedorf (2056):** additionally an overall MAE of at most 0.8 of the persistence MAE.
- **Bands:** a claim about a risk band (low, normal, flood) is required only for evaluable bands (see below). A band that is not evaluable is reported with its rows and episodes and is not part of the criterion.
- **Segment:** the overall MAE targets (beat persistence at every station, 3 cm at Andermatt, at most 0.8 of persistence at Seedorf) are judged on the test segment, scored once. Validation is used for model selection only.

## Result: FAIL

- PASS: 2056 beats persistence: ratio 0.839 < 1
- PASS: 2087 beats persistence: ratio 0.705 < 1
- PASS: 2491 beats persistence: ratio 0.922 < 1
- PASS: Andermatt 2087: overall MAE 2.130 cm <= 3 cm
- FAIL: Seedorf 2056: ratio 0.839 <= 0.8 of persistence

Only the overall criterion has a pass or fail. Bands and label groups are reported below.

## Overall per station

```
         variant station  test_rows mae_cm ratio
     persistence    2056       2568  11.96  1.00
     persistence    2087       2568   3.02  1.00
     persistence    2491       2568   1.87  1.00
lightgbm_weather    2056       2568  10.03  0.84
lightgbm_weather    2087       2568   2.13  0.71
lightgbm_weather    2491       2568   1.73  0.92
```

# Evaluation report (test segment)

Feature version: v1, built 2026-12-01T02:19:34Z
Newest data fetched: BAFU 2026-12-01T02:14:42Z, weather 2026-12-01T02:15:18Z
Unvalidated test labels per station: 2056 100%, 2087 100%, 2491 100%
Most test scores rest on labels BAFU has not validated yet (release state empty or 1).

How to read: ratio = MAE of the model / MAE of persistence (below 1 beats persistence).
A band is 'not evaluable' with fewer than 5 separate episodes (low and flood) or no rows; it then has no MAE and no ratio. 'pooled' = scored over the rows of all three stations. 'rows' is always the station's own row count, so a station with 0 rows in a pooled band shows no MAE and no ratio. High water is judged by the flood band.

## Ratio to persistence per band

```
station   band  rows  episodes  evaluable  pooled                             reason lightgbm_weather persistence
   2056    low    49         6       True   False                                                0.66        1.00
   2056 normal  2485         1       True   False                                                0.87        1.00
   2056  flood    34         3      False   False 3 episodes, 5 needed; pooled set 4                             
   2087    low     0         0       True    True                            no rows                             
   2087 normal  2548         1       True   False                                                0.75        1.00
   2087  flood    20         3      False   False 3 episodes, 5 needed; pooled set 4                             
   2491    low   626        14       True   False                                                1.19        1.00
   2491 normal  1941         6       True   False                                                0.90        1.00
   2491  flood     1         1      False   False 1 episodes, 5 needed; pooled set 4                             
```

## MAE in cm per band, lightgbm_weather

```
station   band  rows  evaluable  pooled                             reason mae_cm ratio
   2056    low    49       True   False                                      5.97  0.66
   2056 normal  2485       True   False                                      9.84  0.87
   2056  flood    34      False   False 3 episodes, 5 needed; pooled set 4             
   2087    low     0       True    True                            no rows             
   2087 normal  2548       True   False                                      2.02  0.75
   2087  flood    20      False   False 3 episodes, 5 needed; pooled set 4             
   2491    low   626       True   False                                      0.78  1.19
   2491 normal  1941       True   False                                      2.03  0.90
   2491  flood     1      False   False 1 episodes, 5 needed; pooled set 4             
```

## Validated and unvalidated labels

```
station  rows  unvalidated_rows unvalidated_share
   2056  2568              2568              100%
   2087  2568              2567              100%
   2491  2568              2568              100%
```

lightgbm_weather, rule applied per group and band:

```
station       group   band  rows  episodes  evaluable               reason mae_cm ratio
   2056   validated    low     0         0      False              no rows             
   2056   validated normal     0         0      False              no rows             
   2056   validated  flood     0         0      False              no rows             
   2056 unvalidated    low    49         6       True                        5.97  0.66
   2056 unvalidated normal  2485         1       True                        9.84  0.87
   2056 unvalidated  flood    34         3      False 3 episodes, 5 needed             
   2087   validated    low     0         0      False              no rows             
   2087   validated normal     1         1       True                        0.24  0.30
   2087   validated  flood     0         0      False              no rows             
   2087 unvalidated    low     0         0      False              no rows             
   2087 unvalidated normal  2547         1       True                        2.02  0.75
   2087 unvalidated  flood    20         3      False 3 episodes, 5 needed             
   2491   validated    low     0         0      False              no rows             
   2491   validated normal     0         0      False              no rows             
   2491   validated  flood     0         0      False              no rows             
   2491 unvalidated    low   626        14       True                        0.78  1.19
   2491 unvalidated normal  1941         6       True                        2.03  0.90
   2491 unvalidated  flood     1         1      False 1 episodes, 5 needed             
```

