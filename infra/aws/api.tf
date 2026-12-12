# ---- 推論の経路: AWS Secrets Manager、AWS Lambda、HTTP API ----

resource "aws_secretsmanager_secret" "databricks_sp" {
  name                    = "advent2026/databricks-sp"
  description             = "advent2026-lambda-spのクライアントIDとOAuthシークレット(値はaws_setup.pyで入れる)"
  recovery_window_in_days = 0 # 検証後にすぐ削除できるようにする
}

resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/advent2026-predict"
  retention_in_days = 14
}

data "aws_iam_policy_document" "lambda_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda" {
  name               = "advent2026-predict"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

data "aws_iam_policy_document" "lambda" {
  statement {
    sid       = "ReadDatabricksSecret"
    actions   = ["secretsmanager:GetSecretValue"]
    resources = [aws_secretsmanager_secret.databricks_sp.arn]
  }
  statement {
    sid       = "WriteLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.lambda.arn}:*"]
  }
}

resource "aws_iam_role_policy" "lambda" {
  name   = "advent2026-predict"
  role   = aws_iam_role.lambda.id
  policy = data.aws_iam_policy_document.lambda.json
}

data "archive_file" "lambda" {
  type        = "zip"
  source_file = "${path.module}/lambda/handler.py"
  output_path = "${path.module}/build/predict.zip"
}

resource "aws_lambda_function" "predict" {
  function_name    = "advent2026-predict"
  role             = aws_iam_role.lambda.arn
  runtime          = "python3.14"
  architectures    = ["arm64"]
  handler          = "handler.lambda_handler"
  filename         = data.archive_file.lambda.output_path
  source_code_hash = data.archive_file.lambda.output_base64sha256
  timeout          = 29 # HTTP APIの統合タイムアウト(30秒)より短くする
  memory_size      = 256

  environment {
    variables = {
      DATABRICKS_HOST          = var.databricks_host
      SERVING_ENDPOINT         = var.serving_endpoint
      SECRET_ID                = aws_secretsmanager_secret.databricks_sp.name
      UPSTREAM_TIMEOUT_SECONDS = tostring(var.upstream_timeout_seconds)
      TIME_COLUMNS             = var.time_columns
    }
  }

  logging_config {
    log_format            = "JSON"
    application_log_level = "INFO"
    system_log_level      = "INFO" # platform.reportを残す
    log_group             = aws_cloudwatch_log_group.lambda.name
  }

  depends_on = [aws_iam_role_policy.lambda]
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/apigateway/advent2026-api"
  retention_in_days = 14
}

resource "aws_apigatewayv2_api" "this" {
  name          = "advent2026-api"
  protocol_type = "HTTP"
}

resource "aws_apigatewayv2_integration" "predict" {
  api_id                 = aws_apigatewayv2_api.this.id
  integration_type       = "AWS_PROXY"
  integration_method     = "POST"
  integration_uri        = aws_lambda_function.predict.invoke_arn
  payload_format_version = "2.0"
  timeout_milliseconds   = 30000
}

resource "aws_apigatewayv2_route" "predict" {
  api_id             = aws_apigatewayv2_api.this.id
  route_key          = "POST /predict"
  target             = "integrations/${aws_apigatewayv2_integration.predict.id}"
  authorization_type = "AWS_IAM"
}

resource "aws_apigatewayv2_stage" "default" {
  api_id      = aws_apigatewayv2_api.this.id
  name        = "$default"
  auto_deploy = true

  default_route_settings {
    throttling_burst_limit = 10
    throttling_rate_limit  = 5
  }

  access_log_settings {
    destination_arn = aws_cloudwatch_log_group.api.arn
    format = jsonencode({
      requestId            = "$context.requestId"
      requestTime          = "$context.requestTime"
      routeKey             = "$context.routeKey"
      status               = "$context.status"
      callerArn            = "$context.identity.userArn"
      integrationRequestId = "$context.integration.requestId"
      integrationStatus    = "$context.integration.status"
      integrationLatency   = "$context.integrationLatency"
      responseLatency      = "$context.responseLatency"
      integrationError     = "$context.integrationErrorMessage"
      errorMessage         = "$context.error.message"
      responseLength       = "$context.responseLength"
    })
  }
}

resource "aws_lambda_permission" "apigw" {
  statement_id  = "AllowInvokeFromHttpApi"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.predict.function_name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_apigatewayv2_api.this.execution_arn}/*/*/predict"
}

# ---- 検証でAPIを呼ぶクライアントのロール ----

data "aws_iam_policy_document" "client_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "AWS"
      identifiers = ["arn:aws:iam::${local.account_id}:root"] # 同じアカウントで引き受けを許されたIDだけ
    }
  }
}

resource "aws_iam_role" "api_client" {
  name               = "advent2026-api-client"
  assume_role_policy = data.aws_iam_policy_document.client_trust.json
}

data "aws_iam_policy_document" "api_invoke" {
  statement {
    actions   = ["execute-api:Invoke"]
    resources = ["${aws_apigatewayv2_api.this.execution_arn}/*/POST/predict"]
  }
}

resource "aws_iam_role_policy" "api_client" {
  name   = "advent2026-api-invoke"
  role   = aws_iam_role.api_client.id
  policy = data.aws_iam_policy_document.api_invoke.json
}
