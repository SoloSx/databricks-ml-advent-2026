-- Databricks notebook source
-- advent2026-wh(Serverless SQL Warehouse)にアタッチして、上から順に実行する

-- COMMAND ----------

SELECT current_version().dbsql_version AS dbsql_version, current_timezone() AS session_time_zone;

-- COMMAND ----------

CREATE FOREIGN CATALOG IF NOT EXISTS advent2026_ops
USING CONNECTION advent2026_ops_pg
OPTIONS (database 'taxi_ops');

-- COMMAND ----------

ALTER CATALOG advent2026_ops SET TAGS ('project' = 'advent2026', 'day' = '07');

-- COMMAND ----------

-- REFRESH FOREIGN CATALOGはPostgreSQLのinformation_schemaまで読み込んで失敗したので、使うスキーマだけを更新する
REFRESH FOREIGN SCHEMA advent2026_ops.public;

-- COMMAND ----------

SHOW SCHEMAS IN advent2026_ops;

-- COMMAND ----------

SHOW TABLES IN advent2026_ops.public;

-- COMMAND ----------

DESCRIBE TABLE advent2026_ops.public.zone_events;

-- COMMAND ----------

DESCRIBE TABLE advent2026_ops.public.trips_live;

-- COMMAND ----------

-- Step.2の最後に表示した5行と同じ時刻で見えるかを確かめる
SELECT event_row_id, start_time, end_time
FROM advent2026_ops.public.zone_events
ORDER BY event_row_id
LIMIT 5;

-- COMMAND ----------

-- 分析用のグループには、イベント情報だけを読めるようにする(trips_liveは渡さない)
GRANT USE CATALOG ON CATALOG advent2026_ops TO `<group-name>`;
GRANT USE SCHEMA ON SCHEMA advent2026_ops.public TO `<group-name>`;
GRANT SELECT ON TABLE advent2026_ops.public.zone_events TO `<group-name>`;

-- COMMAND ----------

CREATE OR REPLACE VIEW advent2026.features.zone_hourly_events
COMMENT 'advent2026 day07: zone_hourly_demandに、外部カタログadvent2026_opsのイベント情報を1時間単位で結合したビュー'
AS
WITH demand_events AS (
  -- 需要に関係しそうな種類だけを使う
  SELECT event_row_id, borough, location_id, start_time, end_time
  FROM advent2026_ops.public.zone_events
  WHERE start_time >= TIMESTAMP '2025-01-01 00:00:00'
    AND start_time <  TIMESTAMP '2025-07-01 00:00:00'
    AND event_type IN ('Special Event', 'Parade', 'Street Festival', 'Street Event',
                       'Athletic Race / Tour', 'Single Block Festival', 'Block Party',
                       'Plaza Event', 'Plaza Partner Event', 'Religious Event',
                       'Open Street Partner Event')
),
event_hours AS (
  -- 開始から終了までに重なる1時間ごとの行に展開する
  SELECT
    event_row_id,
    borough,
    location_id,
    explode(sequence(
      date_trunc('HOUR', start_time),
      greatest(date_trunc('HOUR', start_time), date_trunc('HOUR', end_time - INTERVAL 1 SECOND)),
      INTERVAL 1 HOUR
    )) AS event_hour
  FROM demand_events
  WHERE end_time > start_time
    AND end_time <= start_time + INTERVAL 7 DAYS
),
zone_hour AS (
  SELECT location_id AS zone_id, event_hour, COUNT(DISTINCT event_row_id) AS events_in_zone
  FROM event_hours
  WHERE location_id IS NOT NULL
  GROUP BY location_id, event_hour
),
borough_hour AS (
  SELECT borough, event_hour, COUNT(DISTINCT event_row_id) AS events_in_borough
  FROM event_hours
  GROUP BY borough, event_hour
)
SELECT
  d.zone_id,
  d.pickup_hour,
  d.pickup_count,
  z.Borough AS borough,
  CAST(COALESCE(zh.events_in_zone, 0) AS INT) AS events_in_zone,
  CAST(COALESCE(bh.events_in_borough, 0) AS INT) AS events_in_borough
FROM advent2026.features.zone_hourly_demand AS d
JOIN advent2026.raw.taxi_zones AS z
  ON z.LocationID = d.zone_id
LEFT JOIN zone_hour AS zh
  ON zh.zone_id = d.zone_id AND zh.event_hour = d.pickup_hour
LEFT JOIN borough_hour AS bh
  ON bh.borough = z.Borough AND bh.event_hour = d.pickup_hour
WHERE d.pickup_hour >= TIMESTAMP '2025-01-01 00:00:00'
  AND d.pickup_hour <  TIMESTAMP '2025-07-01 00:00:00';

-- COMMAND ----------

SELECT *
FROM advent2026.features.zone_hourly_events
WHERE events_in_zone > 0
ORDER BY events_in_zone DESC, pickup_hour
LIMIT 20;

-- COMMAND ----------

-- P1: 時刻の範囲
EXPLAIN FORMATTED
SELECT event_row_id, event_name, start_time
FROM advent2026_ops.public.zone_events
WHERE start_time >= TIMESTAMP '2025-04-01 00:00:00'
  AND start_time <  TIMESTAMP '2025-05-01 00:00:00';

-- COMMAND ----------

-- P2: IN
EXPLAIN FORMATTED
SELECT event_row_id, event_name
FROM advent2026_ops.public.zone_events
WHERE event_type IN ('Parade', 'Street Festival');

-- COMMAND ----------

-- P3: 集計
EXPLAIN FORMATTED
SELECT borough, COUNT(*) AS n
FROM advent2026_ops.public.zone_events
GROUP BY borough;

-- COMMAND ----------

-- P4: 並べ替えとLIMIT
EXPLAIN FORMATTED
SELECT event_name, start_time
FROM advent2026_ops.public.zone_events
ORDER BY start_time DESC
LIMIT 10;

-- COMMAND ----------

-- P5: ILIKE
EXPLAIN FORMATTED
SELECT event_row_id, event_name
FROM advent2026_ops.public.zone_events
WHERE event_name ILIKE '%parade%';

-- COMMAND ----------

-- P6: ILIKEと時刻の範囲をANDでつなぐ
EXPLAIN FORMATTED
SELECT event_row_id, event_name
FROM advent2026_ops.public.zone_events
WHERE event_name ILIKE '%parade%'
  AND start_time >= TIMESTAMP '2025-04-01 00:00:00';

-- COMMAND ----------

-- P7: 日時の関数を使った条件
EXPLAIN FORMATTED
SELECT event_row_id, event_name
FROM advent2026_ops.public.zone_events
WHERE date_trunc('DAY', start_time) = TIMESTAMP '2025-04-01 00:00:00';

-- COMMAND ----------

-- P8: ウィンドウ関数
EXPLAIN FORMATTED
SELECT event_row_id, location_id, start_time,
       ROW_NUMBER() OVER (PARTITION BY location_id ORDER BY start_time) AS rn
FROM advent2026_ops.public.zone_events
WHERE location_id IS NOT NULL;

-- COMMAND ----------

-- P9とP10: 外部テーブルどうしの結合(プレビューを有効にする前と後に同じ文を実行する)
EXPLAIN FORMATTED
SELECT e.event_row_id, COUNT(t.trip_id) AS trips
FROM advent2026_ops.public.zone_events AS e
INNER JOIN advent2026_ops.public.trips_live AS t
  ON t.pu_location_id = e.location_id
 AND t.pickup_datetime >= e.start_time
 AND t.pickup_datetime <  e.end_time
GROUP BY e.event_row_id;

-- COMMAND ----------

-- P11: Databricksのテーブルとの結合(Step.6のビュー)
EXPLAIN FORMATTED
SELECT borough, AVG(pickup_count) AS avg_pickups
FROM advent2026.features.zone_hourly_events
WHERE pickup_hour >= TIMESTAMP '2025-01-01 00:00:00'
  AND pickup_hour <  TIMESTAMP '2025-04-01 00:00:00'
GROUP BY borough;

-- COMMAND ----------

-- P12: Step.6のビューで、イベントの列を使う集計(検証4の(a)と同じ形)
EXPLAIN FORMATTED
SELECT borough, events_in_zone > 0 AS has_zone_event, AVG(pickup_count) AS avg_pickups
FROM advent2026.features.zone_hourly_events
WHERE pickup_hour < TIMESTAMP '2025-04-01 00:00:00'
GROUP BY borough, events_in_zone > 0;

-- COMMAND ----------

CREATE OR REPLACE TABLE advent2026.raw.zone_events_copy
COMMENT 'advent2026 day07: クエリ時間の比較用。検証後に削除する'
AS SELECT * FROM advent2026_ops.public.zone_events;

-- COMMAND ----------

-- (a) 行政区ごとの、イベントの有無による平均乗車数
SELECT
  borough,
  events_in_zone > 0 AS has_zone_event,
  COUNT(*) AS zone_hours,
  AVG(pickup_count) AS avg_pickups
FROM advent2026.features.zone_hourly_events
WHERE pickup_hour < TIMESTAMP '2025-04-01 00:00:00'
GROUP BY borough, events_in_zone > 0
ORDER BY borough, has_zone_event;

-- COMMAND ----------

-- (b) 同じゾーン、曜日、時刻の組の中での、イベントの有無による差と比
WITH base AS (
  SELECT
    zone_id,
    dayofweek(pickup_hour) AS dow,
    hour(pickup_hour) AS hod,
    events_in_zone > 0 AS has_event,
    pickup_count
  FROM advent2026.features.zone_hourly_events
  WHERE pickup_hour < TIMESTAMP '2025-04-01 00:00:00'
),
cell AS (
  SELECT
    zone_id, dow, hod,
    AVG(CASE WHEN has_event THEN pickup_count END) AS avg_with_event,
    AVG(CASE WHEN NOT has_event THEN pickup_count END) AS avg_without_event,
    COUNT_IF(has_event) AS event_hours
  FROM base
  GROUP BY zone_id, dow, hod
)
SELECT
  COUNT(*) AS cells,
  SUM(event_hours) AS event_hours,
  AVG(avg_with_event - avg_without_event) AS mean_diff,
  percentile_approx(avg_with_event / NULLIF(avg_without_event, 0), 0.5) AS median_ratio
FROM cell
WHERE avg_with_event IS NOT NULL
  AND avg_without_event IS NOT NULL;

-- COMMAND ----------

DROP TABLE IF EXISTS advent2026.raw.zone_events_copy;

-- COMMAND ----------

-- シークレットを扱う後日の記事の検証が終わったあとに、次の3行のコメントを外して、このセルだけを実行する
-- (ノートブックをまとめて実行したときに、後の日に使うビュー、外部カタログ、接続が消えないよう、コメントにしてある)
-- DROP VIEW IF EXISTS advent2026.features.zone_hourly_events;
-- DROP CATALOG IF EXISTS advent2026_ops CASCADE;
-- DROP CONNECTION IF EXISTS advent2026_ops_pg;
