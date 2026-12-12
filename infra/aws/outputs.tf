output "bucket" {
  value = aws_s3_bucket.landing.bucket
}

output "uc_role_arn" {
  value = aws_iam_role.uc_landing.arn
}

output "predict_url" {
  value = "${trimsuffix(aws_apigatewayv2_stage.default.invoke_url, "/")}/predict"
}

output "api_client_role_arn" {
  value = aws_iam_role.api_client.arn
}

output "secret_name" {
  value = aws_secretsmanager_secret.databricks_sp.name
}
