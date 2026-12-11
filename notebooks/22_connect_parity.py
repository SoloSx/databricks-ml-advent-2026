# Databricks notebook source
# MAGIC %pip install "databricks-feature-engineering==0.18.4" "xgboost==3.2.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_bootstrap

# COMMAND ----------

# 手元のDatabricks Connectで動かすのと同じ処理を、サーバーレスのノートブックで動かす(22日目)
import os

from taxi_demand.parity import NOTEBOOK_RESULT, run_parity
from taxi_demand.session import configure, dumps

result = run_parity(configure(spark), where="notebook")
os.makedirs(os.path.dirname(NOTEBOOK_RESULT), exist_ok=True)
with open(NOTEBOOK_RESULT, "w") as f:
    f.write(dumps(result))
print(dumps(result))

# COMMAND ----------

from taxi_demand.connect_probe import NOTEBOOK_PROBE_RESULT, cleanup, run_checks
from taxi_demand.session import dumps

probe = run_checks(spark)
with open(NOTEBOOK_PROBE_RESULT, "w") as f:
    f.write(dumps(probe))
print(dumps(probe))
# 確認の途中でSparkのセッションが使えなくなると、ここで失敗する。そのときはSQL warehouseで消す
cleanup(spark)
