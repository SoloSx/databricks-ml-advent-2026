-- Databricks notebook source
-- 需要予測の特徴量とラベルの検証SQL。セルごとにSQLエディタへ貼っても動く

-- COMMAND ----------

-- check: grid_by_month
WITH expected AS (
  SELECT CAST(z.id AS INT) AS zone_id, h.pickup_hour
  FROM range(1, 264) AS z
  CROSS JOIN (
    SELECT explode(sequence(TIMESTAMP'2025-01-01 00:00:00', TIMESTAMP'2025-05-31 23:00:00', INTERVAL 1 HOUR)) AS pickup_hour
  ) AS h
)
SELECT
  date_format(coalesce(e.pickup_hour, d.pickup_hour), 'yyyy-MM') AS month,
  count(e.zone_id) AS expected_rows,
  count(d.zone_id) AS actual_rows,
  count_if(d.zone_id IS NULL) AS missing_rows,
  count_if(e.zone_id IS NULL) AS unexpected_rows
FROM expected AS e
FULL OUTER JOIN advent2026.features.zone_hourly_demand AS d
  ON e.zone_id = d.zone_id AND e.pickup_hour = d.pickup_hour
GROUP BY 1
ORDER BY 1;

-- COMMAND ----------

-- check: duplicate_keys
SELECT
  count(*) AS total_rows,
  count(DISTINCT zone_id, pickup_hour) AS distinct_keys,
  count_if(zone_id IS NULL OR pickup_hour IS NULL) AS null_key_rows,
  count_if(pickup_count IS NULL) AS null_label_rows,
  count_if(pickup_count < 0) AS negative_label_rows
FROM advent2026.features.zone_hourly_demand;

-- COMMAND ----------

-- check: label_vs_raw
WITH trips AS (
  SELECT
    CAST(PULocationID AS INT) AS zone_id,
    date_trunc('HOUR', tpep_pickup_datetime) AS pickup_hour
  FROM advent2026.raw.yellow_trips
  -- 1日目と同じ除外条件。2025-06は再生用の月なので含めない
  WHERE date_format(tpep_pickup_datetime, 'yyyy-MM') = source_month
    AND tpep_pickup_datetime < TIMESTAMP'2025-06-01 00:00:00'
    AND trip_distance >= 0
    AND tpep_pickup_datetime <= tpep_dropoff_datetime
    AND PULocationID BETWEEN 1 AND 263
),
recomputed AS (
  SELECT zone_id, pickup_hour, count(*) AS pickup_count
  FROM trips
  GROUP BY zone_id, pickup_hour
)
SELECT
  count(d.zone_id) AS table_rows,
  count_if(d.zone_id IS NULL) AS raw_only_rows,
  count_if(d.zone_id IS NOT NULL AND d.pickup_count <> coalesce(r.pickup_count, 0)) AS mismatched_rows,
  sum(abs(coalesce(d.pickup_count, 0) - coalesce(r.pickup_count, 0))) AS abs_diff_total,
  sum(d.pickup_count) AS table_pickups,
  sum(r.pickup_count) AS raw_pickups
FROM advent2026.features.zone_hourly_demand AS d
FULL OUTER JOIN recomputed AS r
  ON d.zone_id = r.zone_id AND d.pickup_hour = r.pickup_hour;

-- COMMAND ----------

-- check: feature_leakage
-- ok_*はtより前の行だけ、leak_*はウィンドウを1時間後ろにずらした値(same_hour_1wはtの167時間前)。ROWSのウィンドウはグリッドに欠けがないことが前提
WITH expected AS (
  SELECT
    zone_id,
    pickup_hour,
    lag(pickup_count, 1) OVER (PARTITION BY zone_id ORDER BY pickup_hour) AS ok_1h,
    pickup_count AS leak_1h,
    avg(pickup_count) OVER (PARTITION BY zone_id ORDER BY pickup_hour ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING) AS ok_avg_24h,
    avg(pickup_count) OVER (PARTITION BY zone_id ORDER BY pickup_hour ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) AS leak_avg_24h,
    avg(pickup_count) OVER (PARTITION BY zone_id ORDER BY pickup_hour ROWS BETWEEN 168 PRECEDING AND 1 PRECEDING) AS ok_avg_168h,
    avg(pickup_count) OVER (PARTITION BY zone_id ORDER BY pickup_hour ROWS BETWEEN 167 PRECEDING AND CURRENT ROW) AS leak_avg_168h,
    lag(pickup_count, 168) OVER (PARTITION BY zone_id ORDER BY pickup_hour) AS ok_same_hour_1w,
    lag(pickup_count, 167) OVER (PARTITION BY zone_id ORDER BY pickup_hour) AS leak_same_hour_1w
  FROM advent2026.features.zone_hourly_demand
),
joined AS (
  SELECT s.pickups_1h, s.pickups_avg_24h, s.pickups_avg_168h, s.pickups_same_hour_1w, e.*
  FROM advent2026.features.training_set_snapshot AS s
  JOIN expected AS e
    ON s.zone_id = e.zone_id AND s.pickup_hour = e.pickup_hour
  -- 168時間分の過去がそろう2025-01-08以降だけを比べる
  WHERE s.pickup_hour >= TIMESTAMP'2025-01-08 00:00:00'
),
long AS (
  SELECT 'pickups_1h' AS feature, CAST(pickups_1h AS DOUBLE) AS actual, CAST(ok_1h AS DOUBLE) AS ok, CAST(leak_1h AS DOUBLE) AS leak FROM joined
  UNION ALL SELECT 'pickups_avg_24h', pickups_avg_24h, ok_avg_24h, leak_avg_24h FROM joined
  UNION ALL SELECT 'pickups_avg_168h', pickups_avg_168h, ok_avg_168h, leak_avg_168h FROM joined
  UNION ALL SELECT 'pickups_same_hour_1w', pickups_same_hour_1w, ok_same_hour_1w, leak_same_hour_1w FROM joined
)
SELECT
  feature,
  count(*) AS compared_rows,
  count_if(abs(ok - leak) > 1e-6) AS distinguishable_rows,
  count_if(abs(actual - ok) <= 1e-6) AS match_ok,
  count_if(abs(actual - leak) <= 1e-6 AND abs(actual - ok) > 1e-6) AS match_leak_only,
  count_if(actual IS NULL) AS null_actual
FROM long
GROUP BY feature
ORDER BY feature;

-- COMMAND ----------

-- check: zone_distribution
WITH zone_stats AS (
  SELECT
    z.Borough AS borough,
    d.zone_id,
    avg(d.pickup_count) AS mean_per_hour,
    avg(CASE WHEN d.pickup_count = 0 THEN 1.0 ELSE 0.0 END) AS zero_share,
    sum(d.pickup_count) AS pickups
  FROM advent2026.features.zone_hourly_demand AS d
  JOIN advent2026.raw.taxi_zones AS z ON d.zone_id = z.LocationID
  WHERE d.pickup_hour >= TIMESTAMP'2025-01-01 00:00:00' AND d.pickup_hour < TIMESTAMP'2025-04-01 00:00:00'
  GROUP BY z.Borough, d.zone_id
)
SELECT
  borough,
  count(*) AS zones,
  round(sum(pickups) / sum(sum(pickups)) OVER (), 4) AS demand_share,
  round(percentile(mean_per_hour, 0.5), 2) AS median_zone_mean,
  round(max(mean_per_hour), 2) AS max_zone_mean,
  count_if(mean_per_hour < 1) AS zones_below_1_per_hour,
  round(avg(zero_share), 4) AS avg_zero_share
FROM zone_stats
GROUP BY borough
ORDER BY demand_share DESC;

-- COMMAND ----------

-- check: period_shift
WITH labeled AS (
  SELECT
    CASE
      WHEN pickup_hour >= TIMESTAMP'2025-04-01 00:00:00' AND pickup_hour < TIMESTAMP'2025-05-01 00:00:00' THEN 'valid'
      WHEN pickup_hour >= TIMESTAMP'2025-05-01 00:00:00' AND pickup_hour < TIMESTAMP'2025-06-01 00:00:00' THEN 'test'
    END AS period,
    *
  FROM advent2026.features.training_set_snapshot
),
long AS (
  SELECT period, 'label' AS variable, CAST(label AS DOUBLE) AS value FROM labeled
  UNION ALL SELECT period, 'pickups_1h', pickups_1h FROM labeled
  UNION ALL SELECT period, 'pickups_avg_24h', pickups_avg_24h FROM labeled
  UNION ALL SELECT period, 'pickups_avg_168h', pickups_avg_168h FROM labeled
  UNION ALL SELECT period, 'pickups_same_hour_1w', pickups_same_hour_1w FROM labeled
)
SELECT
  variable,
  round(avg(value) FILTER (WHERE period = 'valid'), 3) AS mean_valid,
  round(avg(value) FILTER (WHERE period = 'test'), 3) AS mean_test,
  percentile_approx(value, 0.9) FILTER (WHERE period = 'valid') AS p90_valid,
  percentile_approx(value, 0.9) FILTER (WHERE period = 'test') AS p90_test,
  round(avg(CASE WHEN value = 0 THEN 1.0 ELSE 0.0 END) FILTER (WHERE period = 'valid'), 4) AS zero_share_valid,
  round(avg(CASE WHEN value = 0 THEN 1.0 ELSE 0.0 END) FILTER (WHERE period = 'test'), 4) AS zero_share_test
FROM long
WHERE period IS NOT NULL
GROUP BY variable
ORDER BY variable;
