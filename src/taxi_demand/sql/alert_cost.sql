-- advent2026-cost: 前日(UTC)の連載全体のDBU使用量
-- TODO(確認): SQL warehouseのセッションのタイムゾーンの既定がUTCか(current_date()の日付が変わる)
WITH target AS (
  SELECT date_sub(current_date(), 1) AS usage_date
),
by_feature AS (
  SELECT c.feature, sum(c.dbu) AS dbu
  FROM advent2026.ops.cost_daily AS c
  JOIN target AS t ON c.usage_date = t.usage_date
  GROUP BY c.feature
),
refreshed AS (
  SELECT max(refreshed_at) AS refreshed_at
  FROM advent2026.ops.cost_daily
)
SELECT
  CAST(coalesce(sum(f.dbu), 0) AS DOUBLE) AS daily_dbu,
  max(t.usage_date) AS usage_date,
  max_by(f.feature, f.dbu) AS top_feature,
  CAST(max(f.dbu) AS DOUBLE) AS top_feature_dbu,
  max(r.refreshed_at) AS refreshed_at
FROM target AS t
CROSS JOIN refreshed AS r
LEFT JOIN by_feature AS f ON true
