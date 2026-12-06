-- Databricks notebook source
-- 共有カタログの種類と所有者を見る
DESCRIBE CATALOG EXTENDED advent2026_weather_share;

-- COMMAND ----------

SHOW SCHEMAS IN advent2026_weather_share;

-- COMMAND ----------

SHOW TABLES IN advent2026_weather_share.data;

-- COMMAND ----------

-- 共有されたのがマテリアライズドビューかストリーミングテーブルなら、DESCRIBE EXTENDEDは使えない
DESCRIBE TABLE EXTENDED advent2026_weather_share.data.weather_1hr_history;

-- COMMAND ----------

SELECT * FROM advent2026_weather_share.data.weather_1hr_history LIMIT 10;

-- COMMAND ----------

-- 履歴が共有されているかを確かめる
DESCRIBE HISTORY advent2026_weather_share.data.weather_1hr_history;
