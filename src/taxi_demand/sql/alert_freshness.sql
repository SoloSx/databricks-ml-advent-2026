-- advent2026-freshness: 14日目のジョブのas_ofまでの予測が、何時間ぶん足りないか
WITH expected AS (
  -- 14日目のfeaturesタスクと同じく、取り込んだ最新の乗車時刻を1時間単位に切り捨てた時刻をas_ofとする
  SELECT date_trunc('HOUR', max(CAST(pickup_datetime AS TIMESTAMP))) AS as_of
  FROM advent2026.raw.trips_live
),
predicted AS (
  SELECT
    max(pickup_hour) AS latest_predicted_hour,
    max(scored_at) AS last_scored_at,
    count(*) AS n_predictions
  FROM advent2026.ml.predictions_batch
)
SELECT
  -- 予測か取り込んだ記録がなく差がNULLのときは、大きな値にして必ず条件を満たす
  coalesce(timestampdiff(HOUR, p.latest_predicted_hour, e.as_of), 999999) AS missing_hours,
  e.as_of,
  p.latest_predicted_hour,
  p.last_scored_at,
  timestampdiff(MINUTE, p.last_scored_at, current_timestamp()) AS minutes_since_scored,
  p.n_predictions
FROM expected AS e
CROSS JOIN predicted AS p
