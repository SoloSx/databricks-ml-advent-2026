# 7日目で作ったAmazon RDS for PostgreSQLと、検証専用のVPCを削除する
# 実行: bash infra/aws/rds_ops_delete.sh
set -euo pipefail

REGION="ap-northeast-1"
DB_ID="advent2026-ops"

VPC_ID=$(aws ec2 describe-vpcs --region "$REGION" \
  --filters "Name=tag:Name,Values=${DB_ID}" "Name=tag:project,Values=advent2026" \
  --query 'Vpcs[0].VpcId' --output text)

# 1. DBインスタンスとDBサブネットグループ
aws rds delete-db-instance --region "$REGION" --db-instance-identifier "$DB_ID" \
  --skip-final-snapshot --delete-automated-backups --query 'DBInstance.DBInstanceStatus' --output text
aws rds wait db-instance-deleted --region "$REGION" --db-instance-identifier "$DB_ID"
aws rds delete-db-subnet-group --region "$REGION" --db-subnet-group-name "$DB_ID"

# 2. VPCの中のセキュリティグループ(defaultを除く)、サブネット、ルートテーブル、インターネットゲートウェイ
for SG_ID in $(aws ec2 describe-security-groups --region "$REGION" --filters Name=vpc-id,Values="$VPC_ID" \
    --query "SecurityGroups[?GroupName!='default'].GroupId" --output text); do
  aws ec2 delete-security-group --region "$REGION" --group-id "$SG_ID" > /dev/null
done
for SUBNET_ID in $(aws ec2 describe-subnets --region "$REGION" --filters Name=vpc-id,Values="$VPC_ID" \
    --query 'Subnets[].SubnetId' --output text); do
  aws ec2 delete-subnet --region "$REGION" --subnet-id "$SUBNET_ID"
done
for RTB_ID in $(aws ec2 describe-route-tables --region "$REGION" --filters Name=vpc-id,Values="$VPC_ID" \
    --query 'RouteTables[?!(Associations[?Main])].RouteTableId' --output text); do
  aws ec2 delete-route-table --region "$REGION" --route-table-id "$RTB_ID"
done
for IGW_ID in $(aws ec2 describe-internet-gateways --region "$REGION" \
    --filters Name=attachment.vpc-id,Values="$VPC_ID" --query 'InternetGateways[].InternetGatewayId' --output text); do
  aws ec2 detach-internet-gateway --region "$REGION" --internet-gateway-id "$IGW_ID" --vpc-id "$VPC_ID"
  aws ec2 delete-internet-gateway --region "$REGION" --internet-gateway-id "$IGW_ID"
done

# 3. VPC
aws ec2 delete-vpc --region "$REGION" --vpc-id "$VPC_ID"
echo "deleted ${DB_ID} and ${VPC_ID}"
