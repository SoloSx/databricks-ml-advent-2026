"""25日目のDatabricks側の準備と後片付け。手元のMacから実行する。

PYTHONPATH=src python -m taxi_demand.aws_setup --profile <databricks-profile> --aws-profile <aws-profile> <command>
cleanupは --account-profile <account-profile>(アカウント管理者のプロファイル)も付ける
"""
from __future__ import annotations

import argparse
import json

import boto3
from databricks.sdk import AccountClient, WorkspaceClient
from databricks.sdk.service import catalog, iam, serving

REGION = "ap-northeast-1"
CREDENTIAL_NAME = "advent2026_landing_cred"
LOCATION_NAME = "advent2026_landing"
SP_NAME = "advent2026-lambda-sp"
ENDPOINT_NAME = "advent2026-demand"
SECRET_ID = "advent2026/databricks-sp"


def find_sp(w: WorkspaceClient):
    found = list(w.service_principals_v2.list(filter=f'displayName eq "{SP_NAME}"'))
    if len(found) > 1:
        raise SystemExit(f"{SP_NAME}が{len(found)}件ある")
    return found[0] if found else None


def cmd_credential(w: WorkspaceClient, args) -> None:
    cred = w.storage_credentials.create(
        name=CREDENTIAL_NAME,
        aws_iam_role=catalog.AwsIamRoleRequest(role_arn=args.role_arn),  # 引数の型はAwsIamRoleRequest(SDKの例はAwsIamRole)
        comment="advent2026 25日目: 乗車データを置くAmazon S3のバケット",
        skip_validation=True,  # 信頼ポリシーに外部IDを入れる前なので、作成時の検証は飛ばす
    )
    print("external_id:", cred.aws_iam_role.external_id)
    print("unity_catalog_iam_arn:", cred.aws_iam_role.unity_catalog_iam_arn)


def cmd_validate(w: WorkspaceClient, args) -> None:
    # w.storage_credentials.validateと同じAPI。SDK 0.171.0のValidationResultには
    # 信頼ポリシーの検査の名前(configuration_operation)がないので、応答のJSONをそのまま読む
    res = w.api_client.do("POST", "/api/2.1/unity-catalog/validate-storage-credentials",
                          body={"storage_credential_name": CREDENTIAL_NAME, "url": args.url})
    for r in res.get("results", []):
        print(r.get("operation") or r.get("configuration_operation"), r.get("result"), r.get("message", ""))


def cmd_sp(w: WorkspaceClient, args) -> None:
    sp = find_sp(w) or w.service_principals_v2.create(display_name=SP_NAME, active=True)
    # APIで作ったサービスプリンシパルにはエンタイトルメントが付かない。
    # workspace-accessがないと、/invocationsが403になった(検証2)
    w.service_principals_v2.patch(
        sp.id,
        operations=[iam.Patch(op=iam.PatchOp.ADD, path="entitlements", value=[{"value": "workspace-access"}])],
        schemas=[iam.PatchSchema.URN_IETF_PARAMS_SCIM_API_MESSAGES_2_0_PATCH_OP],
    )
    sp = w.service_principals_v2.get(sp.id)
    print("id:", sp.id, "application_id:", sp.application_id,
          "entitlements:", [e.value for e in sp.entitlements or []])


def cmd_secret(w: WorkspaceClient, args) -> None:
    sp = find_sp(w)
    if sp is None:
        raise SystemExit(f"{SP_NAME}がない。先にspを実行する")
    created = w.service_principal_secrets_proxy.create(
        service_principal_id=str(sp.id),  # SCIMのid(数字)。アプリケーションIDではない
        lifetime=f"{args.days * 86400}s",
    )
    sm = boto3.Session(profile_name=args.aws_profile, region_name=REGION).client("secretsmanager")
    sm.put_secret_value(
        SecretId=SECRET_ID,
        SecretString=json.dumps({"client_id": sp.application_id, "client_secret": created.secret}),
    )
    # シークレットの値は表示しない
    print("secret id:", created.id, "expire_time:", created.expire_time)


def cmd_grant(w: WorkspaceClient, args) -> None:
    sp = find_sp(w)
    if sp is None:
        raise SystemExit(f"{SP_NAME}がない。先にspを実行する")
    ep = w.serving_endpoints.get(ENDPOINT_NAME)
    w.serving_endpoints.update_permissions(
        serving_endpoint_id=ep.id,
        access_control_list=[
            serving.ServingEndpointAccessControlRequest(
                service_principal_name=sp.application_id,  # サービスプリンシパルのアプリケーションID
                permission_level=serving.ServingEndpointPermissionLevel.CAN_QUERY,
            )
        ],
    )
    for acl in w.serving_endpoints.get_permissions(serving_endpoint_id=ep.id).access_control_list or []:
        who = acl.display_name or acl.user_name or acl.group_name  # サービスプリンシパルは表示名で出す
        print(who, [p.permission_level.value for p in acl.all_permissions or []])


def cmd_cleanup(w: WorkspaceClient, args) -> None:
    """外部ロケーションを消してから実行する。サービスプリンシパルのシークレット、本体、資格情報を消す。"""
    if not args.account_profile:
        raise SystemExit("cleanupには--account-profile(アカウント管理者のプロファイル)が要る")
    sp = find_sp(w)
    if sp is not None:
        for s in w.service_principal_secrets_proxy.list(service_principal_id=str(sp.id)):
            w.service_principal_secrets_proxy.delete(service_principal_id=str(sp.id), secret_id=s.id)
        # ワークスペースのAPI(w.service_principals_v2.delete)で消しても、アカウントに残った。
        # アカウントから消すと、ワークスペースからも外れる
        a = AccountClient(profile=args.account_profile)
        for asp in a.service_principals_v2.list(filter=f'applicationId eq "{sp.application_id}"'):
            a.service_principals_v2.delete(id=asp.id)
    w.storage_credentials.delete(name=CREDENTIAL_NAME)
    print("deleted")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", help="Databricks CLIのプロファイル")
    p.add_argument("--aws-profile", help="AWS Secrets Managerに書き込むAWSのプロファイル")
    p.add_argument("--account-profile", help="アカウントのAPIを呼ぶDatabricks CLIのプロファイル(cleanupで使う)")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("credential")
    c.add_argument("--role-arn", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--url", required=True, help="s3://<prefix>-advent2026-landing/")
    sub.add_parser("sp")
    s = sub.add_parser("secret")
    s.add_argument("--days", type=int, default=30, help="OAuthシークレットの有効期間(日)")
    sub.add_parser("grant")
    sub.add_parser("cleanup")
    args = p.parse_args()
    w = WorkspaceClient(profile=args.profile)
    {"credential": cmd_credential, "validate": cmd_validate, "sp": cmd_sp, "secret": cmd_secret,
     "grant": cmd_grant, "cleanup": cmd_cleanup}[args.cmd](w, args)


if __name__ == "__main__":
    main()
