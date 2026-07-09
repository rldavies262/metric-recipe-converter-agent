# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

provider "google" {
  project = var.project_id
  region  = var.region
}

# Service Account for running the deployed Agent
resource "google_service_account" "app_sa" {
  account_id   = "${var.project_name}-sa"
  display_name = "Service Account for Metric Recipe Converter Agent"
  project      = var.project_id
}

# Google Cloud Storage Bucket for Telemetry / Prompt-Response logs
resource "google_storage_bucket" "telemetry_logs" {
  name          = "${var.project_id}-${var.project_name}-telemetry-logs"
  location      = var.region
  project       = var.project_id
  force_destroy = true

  uniform_bucket_level_access = true
}

# Grant Service Account storage creator permissions for Telemetry Uploads
resource "google_storage_bucket_iam_member" "sa_storage_creator" {
  bucket = google_storage_bucket.telemetry_logs.name
  role   = "roles/storage.objectCreator"
  member = "serviceAccount:${google_service_account.app_sa.email}"
}

# Grant Vertex AI user role for accessing LLM models
resource "google_project_iam_member" "sa_vertex_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.app_sa.email}"
}
