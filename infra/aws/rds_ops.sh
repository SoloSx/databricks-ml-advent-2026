# 7日目: 配車システムの運用DBを模したAmazon RDS for PostgreSQLを作る
# 実行: bash infra/aws/rds_ops.sh
set -euo pipefail

REGION="ap-northeast-1"
DB_ID="advent2026-ops"
DB_NAME="taxi_ops"
SG_NAME="advent2026-ops-pg"
VPC_CIDR="10.70.0.0/16"
TAGS="{Key=Name,Value=${DB_ID}},{Key=project,Value=advent2026},{Key=day,Value=07}"
: "${PG_ADMIN_PASSWORD:?PG_ADMIN_PASSWORD を設定してください}"

# 1. 検証専用のVPCを作る。パブリックアクセスのDBインスタンスには、
#    インターネットゲートウェイと、DNSホスト名の有効化と、2つ以上のAZのサブネットが要る
VPC_ID=$(aws ec2 create-vpc --region "$REGION" --cidr-block "$VPC_CIDR" \
  --tag-specifications "ResourceType=vpc,Tags=[${TAGS}]" \
  --query 'Vpc.VpcId' --output text)
aws ec2 modify-vpc-attribute --region "$REGION" --vpc-id "$VPC_ID" --enable-dns-hostnames
IGW_ID=$(aws ec2 create-internet-gateway --region "$REGION" \
  --tag-specifications "ResourceType=internet-gateway,Tags=[${TAGS}]" \
  --query 'InternetGateway.InternetGatewayId' --output text)
aws ec2 attach-internet-gateway --region "$REGION" --vpc-id "$VPC_ID" --internet-gateway-id "$IGW_ID"
RTB_ID=$(aws ec2 create-route-table --region "$REGION" --vpc-id "$VPC_ID" \
  --tag-specifications "ResourceType=route-table,Tags=[${TAGS}]" \
  --query 'RouteTable.RouteTableId' --output text)
aws ec2 create-route --region "$REGION" --route-table-id "$RTB_ID" \
  --destination-cidr-block 0.0.0.0/0 --gateway-id "$IGW_ID" > /dev/null

SUBNET_IDS=""
i=0
for AZ in $(aws ec2 describe-availability-zones --region "$REGION" \
    --query 'AvailabilityZones[?State==`available`].ZoneName' --output text | tr '\t' '\n' | head -n 2); do
  SUBNET_ID=$(aws ec2 create-subnet --region "$REGION" --vpc-id "$VPC_ID" \
    --availability-zone "$AZ" --cidr-block "10.70.${i}.0/24" \
    --tag-specifications "ResourceType=subnet,Tags=[${TAGS}]" \
    --query 'Subnet.SubnetId' --output text)
  aws ec2 associate-route-table --region "$REGION" --route-table-id "$RTB_ID" --subnet-id "$SUBNET_ID" > /dev/null
  SUBNET_IDS="${SUBNET_IDS} ${SUBNET_ID}"
  i=$((i + 1))
done

aws rds create-db-subnet-group --region "$REGION" \
  --db-subnet-group-name "$DB_ID" \
  --db-subnet-group-description "advent2026 ops PostgreSQL" \
  --subnet-ids $SUBNET_IDS \
  --tags Key=project,Value=advent2026 Key=day,Value=07 > /dev/null

# 2. セキュリティグループを作り、手元のPCのグローバルIPから5432番を許可する(テーブル作成とイベント情報の投入に使う)
SG_ID=$(aws ec2 create-security-group --region "$REGION" \
  --group-name "$SG_NAME" \
  --description "advent2026 ops PostgreSQL" \
  --vpc-id "$VPC_ID" \
  --tag-specifications "ResourceType=security-group,Tags=[${TAGS}]" \
  --query 'GroupId' --output text)

MY_IP=$(curl -s https://checkip.amazonaws.com)
aws ec2 authorize-security-group-ingress --region "$REGION" \
  --group-id "$SG_ID" \
  --ip-permissions "IpProtocol=tcp,FromPort=5432,ToPort=5432,IpRanges=[{CidrIp=${MY_IP}/32,Description=local-loader}]" \
  > /dev/null

# 3. PostgreSQL 16の最新のマイナーバージョンを選ぶ
ENGINE_VERSION=$(aws rds describe-db-engine-versions --region "$REGION" \
  --engine postgres \
  --query "DBEngineVersions[?MajorEngineVersion=='16'].EngineVersion | [-1]" \
  --output text)

# 4. DBインスタンスを作る
aws rds create-db-instance --region "$REGION" \
  --db-instance-identifier "$DB_ID" \
  --db-instance-class db.t4g.micro \
  --engine postgres \
  --engine-version "$ENGINE_VERSION" \
  --allocated-storage 20 \
  --storage-type gp3 \
  --storage-encrypted \
  --db-name "$DB_NAME" \
  --master-username postgres_admin \
  --master-user-password "$PG_ADMIN_PASSWORD" \
  --db-subnet-group-name "$DB_ID" \
  --vpc-security-group-ids "$SG_ID" \
  --publicly-accessible \
  --no-multi-az \
  --backup-retention-period 0 \
  --tags Key=project,Value=advent2026 Key=day,Value=07 \
  --query 'DBInstance.DBInstanceStatus' --output text

aws rds wait db-instance-available --region "$REGION" --db-instance-identifier "$DB_ID"

aws rds describe-db-instances --region "$REGION" --db-instance-identifier "$DB_ID" \
  --query 'DBInstances[0].[Endpoint.Address,Endpoint.Port,EngineVersion]' --output text
echo "VPC_ID=${VPC_ID} SG_ID=${SG_ID}"
