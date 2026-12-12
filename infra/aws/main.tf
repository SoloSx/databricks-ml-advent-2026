terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.75" # 検証では6.75.0(.terraform.lock.hcl)
    }
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.4"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      project = "advent2026"
      day     = "25"
    }
  }
}

variable "region" {
  type    = string
  default = "ap-northeast-1"
}

variable "prefix" {
  type        = string
  description = "バケット名の接頭辞。英小文字、数字、ハイフンだけにする(ドットは使わない)"
  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9-]{1,42}[a-z0-9]$", var.prefix))
    error_message = "prefixは英小文字、数字、ハイフンの3〜44文字にする。"
  }
}

variable "databricks_host" {
  type        = string
  description = "https://<workspace-url>"
}

variable "uc_external_id" {
  type        = string
  default     = "0000"
  description = "ストレージ資格情報の外部ID。資格情報を作るまではプレースホルダ"
}

variable "uc_self_assume" {
  type        = bool
  default     = false
  description = "trueでロール自身を信頼に加える。ロールができてから有効にする"
}

variable "serving_endpoint" {
  type    = string
  default = "advent2026-demand"
}

variable "time_columns" {
  type        = string
  default     = "target_hour"
  description = "エンドポイントへ時刻を渡す列(カンマ区切り)"
}

variable "upstream_timeout_seconds" {
  type    = number
  default = 25
}

data "aws_caller_identity" "current" {}

locals {
  account_id     = data.aws_caller_identity.current.account_id
  bucket         = "${var.prefix}-advent2026-landing"
  uc_role_name   = "advent2026-uc-landing"
  uc_role_arn    = "arn:aws:iam::${local.account_id}:role/${local.uc_role_name}"
  uc_master_role = "arn:aws:iam::414351767826:role/unity-catalog-prod-UCMasterRole-14S5ZJVKOTYTL"
}

# ---- データ更新の経路: Amazon S3とストレージ資格情報のIAMロール ----

resource "aws_s3_bucket" "landing" {
  bucket        = local.bucket
  force_destroy = true # 検証後にオブジェクトごと削除する
}

resource "aws_s3_bucket_ownership_controls" "landing" {
  bucket = aws_s3_bucket.landing.id
  rule {
    object_ownership = "BucketOwnerEnforced" # ACLを無効にする
  }
}

resource "aws_s3_bucket_public_access_block" "landing" {
  bucket                  = aws_s3_bucket.landing.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# バケットのイベント通知はファイルイベントを有効にしたときにDatabricksが設定する。
# aws_s3_bucket_notificationを置くと互いに上書きするので置かない。

data "aws_iam_policy_document" "uc_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "AWS"
      identifiers = var.uc_self_assume ? [local.uc_master_role, local.uc_role_arn] : [local.uc_master_role]
    }
    condition {
      test     = "StringEquals"
      variable = "sts:ExternalId"
      values   = [var.uc_external_id]
    }
  }
}

resource "aws_iam_role" "uc_landing" {
  name               = local.uc_role_name
  assume_role_policy = data.aws_iam_policy_document.uc_trust.json
}

data "aws_iam_policy_document" "uc_access" {
  statement {
    sid = "LandingBucket"
    actions = [
      "s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket", "s3:GetBucketLocation",
      "s3:ListBucketMultipartUploads", "s3:ListMultipartUploadParts", "s3:AbortMultipartUpload",
    ]
    resources = [aws_s3_bucket.landing.arn, "${aws_s3_bucket.landing.arn}/*"]
  }
  statement {
    sid       = "SelfAssume"
    actions   = ["sts:AssumeRole"]
    resources = [local.uc_role_arn]
  }
  statement {
    sid = "ManagedFileEventsSetupStatement"
    actions = [
      "s3:GetBucketNotification", "s3:PutBucketNotification",
      "sns:ListSubscriptionsByTopic", "sns:GetTopicAttributes", "sns:SetTopicAttributes", "sns:CreateTopic",
      "sns:TagResource", "sns:Publish", "sns:Subscribe",
      "sqs:CreateQueue", "sqs:DeleteMessage", "sqs:ReceiveMessage", "sqs:SendMessage", "sqs:GetQueueUrl",
      "sqs:GetQueueAttributes", "sqs:SetQueueAttributes", "sqs:TagQueue", "sqs:ChangeMessageVisibility",
      "sqs:PurgeQueue",
    ]
    resources = [aws_s3_bucket.landing.arn, "arn:aws:sqs:*:*:csms-*", "arn:aws:sns:*:*:csms-*"]
  }
  statement {
    sid       = "ManagedFileEventsListStatement"
    actions   = ["sqs:ListQueues", "sqs:ListQueueTags", "sns:ListTopics"]
    resources = ["arn:aws:sqs:*:*:csms-*", "arn:aws:sns:*:*:csms-*"]
  }
  statement {
    sid       = "ManagedFileEventsTeardownStatement"
    actions   = ["sns:Unsubscribe", "sns:DeleteTopic", "sqs:DeleteQueue"]
    resources = ["arn:aws:sqs:*:*:csms-*", "arn:aws:sns:*:*:csms-*"]
  }
}

resource "aws_iam_role_policy" "uc_landing" {
  name   = "advent2026-uc-landing"
  role   = aws_iam_role.uc_landing.id
  policy = data.aws_iam_policy_document.uc_access.json
}
