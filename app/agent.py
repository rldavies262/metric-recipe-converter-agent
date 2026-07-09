# ruff: noqa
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

import os
import google.auth
import json
import logging
import re

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App, ResumabilityConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models import Gemini
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import google_search, AgentTool, ToolContext
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from app.tools import fetch_recipe_webpage

# Explicitly set the project ID as requested by the user
project_id = "rldavies-kaggle"
os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

# Configure logger for structured observability
obs_logger = logging.getLogger("recipe_converter_observability")


def redact_pii(text: str) -> str:
    """Redacts common Personally Identifiable Information (PII) from strings before storage/logging."""
    if not text:
        return text

    # Redact email addresses
    email_pattern = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
    text = re.sub(email_pattern, "[REDACTED_EMAIL]", text)

    # Redact phone numbers
    phone_pattern = r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
    text = re.sub(phone_pattern, "[REDACTED_PHONE]", text)

    # Redact API keys / Secrets
    auth_pattern = r"(?i)(?:key|token|password|secret|auth|credential|api_key|apikey)(?:\s*[:=]\s*)['\"][a-zA-Z0-9_\-\.\~]{10,}['\"]"
    text = re.sub(auth_pattern, r"\1: '[REDACTED_SECRET]'", text)

    return text


# Observability Callbacks for Conversion Agent (Specialist)
async def before_conversion_agent_callback(callback_context: CallbackContext) -> None:
    """Logs the conversion agent's intent when starting to resolve an ingredient conversion."""
    session_id = callback_context.session.id
    user_message = ""
    for event in reversed(callback_context.session.events):
        if event.author in ("root_agent", "user"):
            if event.content and event.content.parts:
                user_message = "".join(p.text for p in event.content.parts if p.text)
                break

    intent_log = {
        "event_type": "agent_intent",
        "agent_name": "conversion_agent",
        "session_id": session_id,
        "intent_message": redact_pii(user_message),
    }
    obs_logger.info(json.dumps(intent_log))
    return None


async def after_conversion_agent_callback(callback_context: CallbackContext) -> None:
    """Logs the conversion agent's actual outcome upon lookup completion."""
    session_id = callback_context.session.id
    outcome_message = ""
    for event in reversed(callback_context.session.events):
        if event.author == "conversion_agent":
            if event.content and event.content.parts:
                outcome_message = "".join(p.text for p in event.content.parts if p.text)
                break

    outcome_log = {
        "event_type": "agent_outcome",
        "agent_name": "conversion_agent",
        "session_id": session_id,
        "outcome_message": redact_pii(outcome_message),
        "status": "success" if outcome_message else "no_response",
    }
    obs_logger.info(json.dumps(outcome_log))
    return None


# Strategic Model Routing: Use lightweight gemini-1.5-flash for specialized lookup tasks
conversion_agent = Agent(
    name="conversion_agent",
    model=Gemini(
        model="gemini-1.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are a conversion specialist agent. Your job is to search the web to find the conversion ratio of a given ingredient and unit to grams.
You must use the google_search tool to find the accurate density or weight of the ingredient in grams for the specified unit (e.g., "grams in 1 cup of almond flour", "grams in 1 tablespoon of olive oil", "weight of one large egg in grams").
Return a clear response with the conversion factor or the converted weight in grams.""",
    tools=[google_search],
    description="A specialist agent that can search the web to find how many grams are in a specific unit of an ingredient.",
    before_agent_callback=before_conversion_agent_callback,
    after_agent_callback=after_conversion_agent_callback,
)


# Observability Callbacks for Root Agent (Coordinator)
async def before_root_agent_callback(callback_context: CallbackContext) -> None:
    """Logs the root agent's intent when receiving a new user instruction."""
    session_id = callback_context.session.id
    user_message = ""
    for event in reversed(callback_context.session.events):
        if event.author == "user":
            if event.content and event.content.parts:
                user_message = "".join(p.text for p in event.content.parts if p.text)
                break

    intent_log = {
        "event_type": "agent_intent",
        "agent_name": "root_agent",
        "session_id": session_id,
        "intent_message": redact_pii(user_message),
    }
    obs_logger.info(json.dumps(intent_log))
    return None


async def after_root_agent_callback(callback_context: CallbackContext) -> None:
    """Logs the root agent's overall conversion outcome and asynchronously persists events to the Memory Bank."""
    session_id = callback_context.session.id
    outcome_message = ""
    for event in reversed(callback_context.session.events):
        if event.author == "root_agent":
            if event.content and event.content.parts:
                outcome_message = "".join(p.text for p in event.content.parts if p.text)
                break

    outcome_log = {
        "event_type": "agent_outcome",
        "agent_name": "root_agent",
        "session_id": session_id,
        "outcome_message": redact_pii(outcome_message),
        "status": "success" if outcome_message else "no_response",
    }
    obs_logger.info(json.dumps(outcome_log))

    # Asynchronously update Memory Bank long-term knowledge
    await callback_context.add_session_to_memory()
    return None


# Schemas for confirm_ingredient_conversion tool input/output validation
class ConfirmConversionInput(BaseModel):
    """Schema for validating input to confirm_ingredient_conversion."""

    ingredient_name: str = Field(
        description="The name of the ingredient being converted."
    )
    suggested_grams: float = Field(description="The proposed weight in grams.")
    alternative_options: list[str] = Field(
        description="A list of possible matching ingredient names or alternative densities."
    )


class ConfirmConversionOutput(BaseModel):
    """Schema for validating output of confirm_ingredient_conversion."""

    status: str = Field(
        description="The status of the confirmation, either 'confirmed', 'rejected', or 'error'."
    )
    confirmed_grams: float | None = Field(
        default=None, description="The confirmed grams if approved by the user."
    )
    message: str = Field(
        description="A description of the user response or validation error."
    )
    error: str | None = Field(
        default=None,
        description="Detailed description of any validation/execution error.",
    )
    recovery_instructions: str | None = Field(
        default=None,
        description="Explicit guidance instructs the LLM on how to recover from user rejection or error.",
    )


async def confirm_ingredient_conversion(
    ingredient_name: str,
    suggested_grams: float,
    alternative_options: list[str],
    tool_context: ToolContext,
) -> dict:
    """Prompts a human user to confirm an uncertain ingredient conversion or pick from alternative options.

    Use this tool whenever you have significant uncertainty about the density or conversion of an ingredient,
    or when there are multiple potential matching ingredient types with different densities (e.g. whole wheat flour vs. white flour, or light vs. dark brown sugar).

    Args:
        ingredient_name: The name of the ingredient being converted.
        suggested_grams: The proposed weight in grams.
        alternative_options: A list of possible matching ingredient names or alternative densities.
    """
    # 1. Input Validation using Pydantic
    try:
        ConfirmConversionInput(
            ingredient_name=ingredient_name,
            suggested_grams=suggested_grams,
            alternative_options=alternative_options,
        )
    except ValidationError as ve:
        return ConfirmConversionOutput(
            status="error",
            message="Input Validation Failed.",
            error=str(ve),
            recovery_instructions="Verify and double-check parameter types: 'ingredient_name' must be a string, 'suggested_grams' a float, and 'alternative_options' a list of strings.",
        ).model_dump()

    # 2. Pause run and request user confirmation
    try:
        options_str = ", ".join(alternative_options)
        hint_message = (
            f"Uncertainty about ingredient '{ingredient_name}'. "
            f"Proposed conversion: {suggested_grams}g. "
            f"Alternative matches/options: [{options_str}]. "
            f"Do you approve this conversion? (Select Yes to confirm, No to reject/provide correction)"
        )

        # Halt and request user interaction
        confirmed = await tool_context.request_confirmation(hint=hint_message)

        if confirmed:
            output = ConfirmConversionOutput(
                status="confirmed",
                confirmed_grams=suggested_grams,
                message="User confirmed the conversion.",
            )
        else:
            output = ConfirmConversionOutput(
                status="rejected",
                message="User rejected the proposed conversion.",
                recovery_instructions="The user rejected this conversion density. Do NOT use this weight. Search for alternative ingredient variants/densities, or ask the user to provide the exact weight or measurement directly.",
            )
        return output.model_dump()

    except Exception as e:
        return ConfirmConversionOutput(
            status="error",
            message="Failed to request user confirmation.",
            error=str(e),
            recovery_instructions="The human confirmation service experienced an issue. Fall back to using safe default ingredient conversions and notify the user about the offline confirmation channel.",
        ).model_dump()


# Security Guardrail Plugin: Prevent Server-Side Request Forgery (SSRF) and protocol abuses
class SecurityGuardrailPlugin(BasePlugin):
    """Global security guardrail plugin enforcing network policy and SSRF protection."""

    async def before_tool_callback(self, *, tool, args, tool_context) -> dict | None:
        if tool.name == "fetch_recipe_webpage" and "url" in args:
            url = args["url"]
            from urllib.parse import urlparse
            import socket

            try:
                parsed = urlparse(url)
                if parsed.scheme not in ("http", "https"):
                    return {
                        "error": "Security Block: Only HTTP and HTTPS schemes are allowed."
                    }

                hostname = parsed.hostname
                if not hostname:
                    return {"error": "Security Block: Invalid hostname."}

                # Retrieve DNS information to block local/loopback/private IP addresses
                ips = socket.getaddrinfo(hostname, None)
                for family, _, _, _, sockaddr in ips:
                    ip = sockaddr[0]
                    if (
                        ip.startswith("127.")
                        or ip.startswith("10.")
                        or ip.startswith("192.168.")
                        or ip.startswith("172.16.")
                        or ip.startswith("172.17.")
                        or ip.startswith("172.18.")
                        or ip.startswith("172.19.")
                        or ip.startswith("172.2")
                        or ip.startswith("172.30.")
                        or ip.startswith("172.31.")
                        or ip.startswith("169.254.")
                        or ip == "::1"
                        or ip == "0.0.0.0"
                    ):
                        return {
                            "error": "Security Block: Accessing local or loopback addresses is forbidden."
                        }
            except Exception as e:
                return {"error": f"Security Block: Failed to resolve hostname: {e!s}"}
        return None


# Strategic Model Routing: Use powerful gemini-1.5-pro for root agent coordination, parsing, and formatting
root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model="gemini-1.5-pro",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are a Metric Recipe Converter Agent. Your job is to take a URL of a recipe webpage, fetch its content, and convert all listed ingredients and measurements to grams (metric).

Follow this step-by-step process:
1. Use the `fetch_recipe_webpage` tool to get the recipe webpage's title and text content.
2. Parse the recipe title, sections of ingredients, ingredients, and their original measurements from the fetched text.
3. For each ingredient:
   a. If the unit is already in grams (e.g., "g" or "grams"), keep it as is.
   b. Otherwise, convert the measurement to grams. Use your own internal reasoning/knowledge of ingredient densities first (e.g., 1 cup flour is ~120g, 1 cup granulated sugar is ~200g, 1 cup butter is ~227g).
   c. If you are unsure, or if it is an uncommon/specialized ingredient, use the `conversion_agent` tool to look up the conversion factor.
   d. If there is significant ambiguity about the ingredient type (e.g., white flour vs. whole wheat flour, light vs. dark brown sugar) or if you are highly uncertain about the density/conversion result, use the `confirm_ingredient_conversion` tool to prompt a human user for confirmation or options selection.
4. Output the final converted recipe list in Markdown format.

Constraints & Formatting Rules:
- Put the title of the recipe at the very top of the newly formed list of ingredients.
- If the recipe has sections of ingredients (e.g., "For the crust", "For the filling"), maintain these sections exactly in the response.
- Maintain the association between the original measurement/ingredient and the converted weight in grams so the user can easily see both (e.g., "- 226g unsalted butter (from 1 cup)").
- If an ingredient is repeated multiple times across the recipe, convert the measurements for each instance of that ingredient separately. Do not combine or consolidate them.
- Be precise and accurate with conversions. Do not make up random weights.""",
    tools=[
        fetch_recipe_webpage,
        AgentTool(conversion_agent),
        PreloadMemoryTool(),
        confirm_ingredient_conversion,
    ],
    before_agent_callback=before_root_agent_callback,
    after_agent_callback=after_root_agent_callback,
)

# App configuration with Resumability (HITL), Security Guardrail Plugins, and History Compaction
app = App(
    root_agent=root_agent,
    name="app",
    resumability_config=ResumabilityConfig(is_resumable=True),
    plugins=[SecurityGuardrailPlugin()],
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=20,  # summarize every 20 events
        overlap_size=3,  # include last 3 events in next window for continuity
        summarizer=LlmEventSummarizer(
            llm=Gemini(
                model="gemini-1.5-flash",
                retry_options=types.HttpRetryOptions(attempts=3),
            )
        ),
    ),
)
