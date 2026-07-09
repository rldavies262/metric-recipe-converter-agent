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
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models import Gemini
from google.adk.tools import google_search, AgentTool
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from app.tools import fetch_recipe_webpage

# Explicitly set the project ID as requested by the user
project_id = "rldavies-kaggle"
os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

# Define the sub-agent that specializes in looking up density/conversions via web search
conversion_agent = Agent(
    name="conversion_agent",
    model=Gemini(
        model="gemini-3.5-flash",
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


# Define the root agent that coordinates the web fetching, parsing, and conversion
root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model="gemini-3.5-flash",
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
4. Output the final converted recipe list in Markdown format.

Constraints & Formatting Rules:
- Put the title of the recipe at the very top of the newly formed list of ingredients.
- If the recipe has sections of ingredients (e.g., "For the crust", "For the filling"), maintain these sections exactly in the response.
- Maintain the association between the original measurement/ingredient and the converted weight in grams so the user can easily see both (e.g., "- 226g unsalted butter (from 1 cup)").
- If an ingredient is repeated multiple times across the recipe, convert the measurements for each instance of that ingredient separately. Do not combine or consolidate them.
- Be precise and accurate with conversions. Do not make up random weights.""",
    tools=[fetch_recipe_webpage, AgentTool(conversion_agent), PreloadMemoryTool()],
    after_agent_callback=generate_memories_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=20,  # summarize every 20 events
        overlap_size=3,  # include last 3 events in next window for continuity
        summarizer=LlmEventSummarizer(
            llm=Gemini(
                model="gemini-3.5-flash",
                retry_options=types.HttpRetryOptions(attempts=3),
            )
        ),
    ),
)
