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

"""Model Armor integration with safe fail-closed behavior on detected threats."""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger("app.plugins.model_armor")


class ModelArmorGuard:
    """Wrapper around Google Cloud Model Armor API for prompt and response screening."""

    def __init__(self) -> None:
        self._client: Any = None
        self._project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        self._location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
        self._template_id = os.environ.get("MODEL_ARMOR_TEMPLATE")

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from google.cloud import modelarmor_v1

                self._client = modelarmor_v1.ModelArmorClient()
            except Exception as e:
                logger.debug("Model Armor client initialization skipped: %s", e)
        return self._client

    def is_safe_prompt(self, text: str) -> bool:
        """Screen user prompt using Model Armor. Returns False if a threat is matched."""
        if not self._template_id or not self._project:
            return True
        try:
            client = self._get_client()
            if not client:
                return True
            from google.cloud import modelarmor_v1

            template_path = f"projects/{self._project}/locations/{self._location}/templates/{self._template_id}"
            req = modelarmor_v1.SanitizeUserPromptRequest(
                name=template_path,
                user_prompt_data=modelarmor_v1.DataItem(text=text),
            )
            resp = client.sanitize_user_prompt(request=req)
            if (
                resp.sanitization_result
                and resp.sanitization_result.filter_match_state
                == modelarmor_v1.FilterMatchState.MATCH_FOUND
            ):
                logger.warning("Model Armor blocked unsafe user prompt.")
                return False
        except Exception as e:
            logger.debug("Model Armor prompt check error (safe bypass): %s", e)
        return True

    def is_safe_response(self, text: str, user_prompt: str = "") -> bool:
        """Screen model response using Model Armor. Returns False if a threat is matched."""
        if not self._template_id or not self._project:
            return True
        try:
            client = self._get_client()
            if not client:
                return True
            from google.cloud import modelarmor_v1

            template_path = f"projects/{self._project}/locations/{self._location}/templates/{self._template_id}"
            req = modelarmor_v1.SanitizeModelResponseRequest(
                name=template_path,
                model_response_data=modelarmor_v1.DataItem(text=text),
                user_prompt=user_prompt,
            )
            resp = client.sanitize_model_response(request=req)
            if (
                resp.sanitization_result
                and resp.sanitization_result.filter_match_state
                == modelarmor_v1.FilterMatchState.MATCH_FOUND
            ):
                logger.warning("Model Armor blocked unsafe model response.")
                return False
        except Exception as e:
            logger.debug("Model Armor response check error (safe bypass): %s", e)
        return True
