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

from app.tools import fetch_recipe_webpage

# Explicitly set the project ID as requested by the user
project_id = "rldavies-kaggle"
os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"


# Strategic Model Routing: Use the lightweight gemini-1.5-flash for specialized lookup tasks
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
)


async def generate_memories_callback(callback_context: CallbackContext) -> None:
    """Asynchronously adds the current session's events to the Memory Bank."""
    await callback_context.add_session_to_memory()
    return None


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
    options_str = ", ".join(alternative_options)
    hint_message = (
        f"Uncertainty about ingredient '{ingredient_name}'. "
        f"Proposed conversion: {suggested_grams}g. "
        f"Alternative matches/options: [{options_str}]. "
        f"Do you approve this conversion? (Select Yes to confirm, No to reject/provide correction)"
    )

    # Request confirmation from the user (pauses execution and resumes on response)
    confirmed = await tool_context.request_confirmation(hint=hint_message)

    if confirmed:
        return {
            "status": "confirmed",
            "confirmed_grams": suggested_grams,
            "message": "User confirmed the conversion.",
        }
    else:
        return {
            "status": "rejected",
            "message": "User rejected the proposed conversion. Please find an alternative conversion or ask for input.",
        }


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


# Strategic Model Routing: Use the powerful gemini-1.5-pro for root agent coordination, parsing, and formatting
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
    after_agent_callback=generate_memories_callback,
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
