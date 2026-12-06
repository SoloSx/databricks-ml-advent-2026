# Databricksのサーバーレスの送信元IP(ap-northeast-1)を、RDSのセキュリティグループの5432番に反映する。
# 定期的に(例: 30日ごと)実行し、増えたIPを足して、なくなったIPを消す。
# 実行: bash infra/aws/allow_databricks_serverless.sh <security-group-id>
set -euo pipefail

REGION="ap-northeast-1"
SG_ID="${1:?使い方: $0 <security-group-id>}"
DESC="databricks-serverless"
STATE_FILE="$(dirname "$0")/.databricks-ip-ranges.json"
NEW_FILE="$(mktemp)"
trap 'rm -f "$NEW_FILE"' EXIT

curl -sSf -o "$NEW_FILE" https://www.databricks.com/networking/v1/ip-ranges.json

NEW_TS=$(jq -r '.timestampSeconds' "$NEW_FILE")
OLD_TS=$( [ -f "$STATE_FILE" ] && jq -r '.timestampSeconds' "$STATE_FILE" || echo "none" )
echo "ip-ranges.json timestampSeconds: previous=${OLD_TS} current=${NEW_TS}"

WANT=$(jq -r --arg region "$REGION" '
  .prefixes[]
  | select(.platform == "aws" and .service == "Databricks" and .type == "outbound" and .region == $region)
  | .ipv4Prefixes[]' "$NEW_FILE" | sort -u)

HAVE=$(aws ec2 describe-security-groups --region "$REGION" --group-ids "$SG_ID" \
  --query "SecurityGroups[0].IpPermissions[?FromPort==\`5432\`].IpRanges[] | [?Description=='${DESC}'].CidrIp" \
  --output text | tr '\t' '\n' | sed -e '/^$/d' -e '/^None$/d' | sort -u)

for cidr in $(comm -13 <(echo "$HAVE") <(echo "$WANT")); do
  echo "add ${cidr}"
  aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$SG_ID" \
    --ip-permissions "IpProtocol=tcp,FromPort=5432,ToPort=5432,IpRanges=[{CidrIp=${cidr},Description=${DESC}}]" \
    > /dev/null
done

for cidr in $(comm -23 <(echo "$HAVE") <(echo "$WANT")); do
  echo "remove ${cidr}"
  aws ec2 revoke-security-group-ingress --region "$REGION" --group-id "$SG_ID" \
    --ip-permissions "IpProtocol=tcp,FromPort=5432,ToPort=5432,IpRanges=[{CidrIp=${cidr}}]" \
    > /dev/null
done

cp "$NEW_FILE" "$STATE_FILE"
