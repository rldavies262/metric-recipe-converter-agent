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

import logging
import os

from google.cloud import secretmanager

logger = logging.getLogger(__name__)


def get_secret(secret_id: str, default: str | None = None) -> str | None:
    """Retrieves a secret version payload from Google Cloud Secret Manager.

    If running locally or if Secret Manager is not accessible, it falls back
    to loading from environment variables.

    Args:
        secret_id: The ID of the secret to retrieve.
        default: Fallback value if the secret is not found.
    """
    # 1. Attempt to fetch from GCP Secret Manager
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "rldavies-kaggle")
    if project_id:
        try:
            client = secretmanager.SecretManagerServiceClient()
            name = f"projects/{project_id}/secrets/{secret_id}/versions/latest"
            response = client.access_secret_version(request={"name": name})
            payload = response.payload.data.decode("UTF-8")
            if payload:
                logger.info(
                    f"Successfully retrieved secret '{secret_id}' from GCP Secret Manager."
                )
                return payload
        except Exception as e:
            logger.debug(
                f"Secret Manager lookup failed for '{secret_id}' (falling back to environment): {e}"
            )

    # 2. Fallback to standard environment variable
    env_val = os.environ.get(secret_id)
    if env_val:
        return env_val

    return default
