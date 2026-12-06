-- advent2026-mae: 実績がそろった最新の24時間の、バッチ推論のMAE
WITH latest_prediction AS (
  -- 同じゾーンと時刻を何度も予測した場合は、最後に推論した予測を使う
  SELECT zone_id, pickup_hour, prediction, label, model_version
  FROM advent2026.ml.inference_log
  WHERE source = 'batch' AND label IS NOT NULL
  QUALIFY row_number() OVER (PARTITION BY zone_id, pickup_hour ORDER BY request_time DESC) = 1
),
recent AS (
  SELECT *
  FROM latest_prediction
  WHERE pickup_hour > (SELECT max(pickup_hour) FROM latest_prediction) - INTERVAL 24 HOURS
),
baseline AS (
  -- 検証期間(2025-04)の予測と実績のMAE
  SELECT avg(abs(prediction - label)) AS baseline_mae
  FROM advent2026.ml.inference_log_baseline
)
SELECT
  round(avg(abs(r.prediction - r.label)), 3) AS mae,
  round(b.baseline_mae * 1.5, 3) AS mae_limit,
  round(b.baseline_mae, 3) AS baseline_mae,
  min(r.pickup_hour) AS window_start,
  max(r.pickup_hour) AS window_end,
  count(*) AS n_predictions,
  array_join(array_sort(collect_set(r.model_version)), ',') AS model_versions
FROM recent AS r
CROSS JOIN baseline AS b
GROUP BY b.baseline_mae
