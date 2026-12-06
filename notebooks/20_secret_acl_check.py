# Databricks notebook source
# 3日目の権限の確認用のサービスプリンシパルを実行者(Run as)にしたジョブで実行する

# COMMAND ----------

import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.workspace import AclPermission

SCOPE = "advent2026"
dbutils.widgets.text("stage", "none")  # none、read、write
w = WorkspaceClient()  # ジョブの実行者(サービスプリンシパル)として認証される


def attempt(fn):
    try:
        return "OK", str(fn())[:80]
    except Exception as e:
        return "NG", f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"


operations = {
    "スコープの一覧": lambda: SCOPE in [s.name for s in dbutils.secrets.listScopes()],
    "キーの一覧": lambda: sorted(m.key for m in dbutils.secrets.list(SCOPE)),
    "値の取得(writer)": lambda: len(dbutils.secrets.get(scope=SCOPE, key="ops-db-writer-password")),
    "値の取得(reader)": lambda: len(dbutils.secrets.get(scope=SCOPE, key="ops-db-reader-password")),
    "SQLのsecret関数": lambda: spark.sql(
        f"SELECT length(secret('{SCOPE}', 'ops-db-reader-password')) AS n").first()["n"],
    "SQLのlist_secrets関数": lambda: spark.sql(f"SELECT count(*) AS n FROM list_secrets('{SCOPE}')").first()["n"],
    "書き込み": lambda: w.secrets.put_secret(scope=SCOPE, key="acl-check", string_value="dummy"),
    "削除": lambda: w.secrets.delete_secret(scope=SCOPE, key="acl-check"),
    "ACLの一覧": lambda: [(a.principal, a.permission.value) for a in w.secrets.list_acls(scope=SCOPE)],
    "ACLの変更": lambda: w.secrets.put_acl(  # 自分にMANAGEを付けようとする
        scope=SCOPE, principal=w.current_user.me().user_name, permission=AclPermission.MANAGE),
}
stage = dbutils.widgets.get("stage")
result = pd.DataFrame([(stage, name, *attempt(fn)) for name, fn in operations.items()],
                      columns=["stage", "operation", "result", "detail"])
display(result)
dbutils.notebook.exit(result.to_json(orient="records", force_ascii=False))  # 手元のcheck-aclが読む
