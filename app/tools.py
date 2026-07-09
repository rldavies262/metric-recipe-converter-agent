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

from pydantic import BaseModel, Field, ValidationError


class FetchRecipeInput(BaseModel):
    """Schema for validating input to the fetch_recipe_webpage tool."""

    url: str = Field(
        description="The absolute HTTP or HTTPS URL of the recipe webpage to fetch."
    )


class FetchRecipeOutput(BaseModel):
    """Schema for validating output of the fetch_recipe_webpage tool."""

    status: str = Field(
        description="The status of the fetch operation, either 'success' or 'error'."
    )
    title: str = Field(default="", description="The HTML title of the recipe webpage.")
    text_content: str = Field(
        default="", description="The main text content parsed from the webpage."
    )
    error: str | None = Field(
        default=None, description="The error message details if fetching failed."
    )
    recovery_instructions: str | None = Field(
        default=None,
        description="Explicit actions/instructions guiding the LLM on how to recover from this error.",
    )


def fetch_recipe_webpage(url: str) -> dict:
    """Fetches the webpage content at the specified URL and returns the parsed title and main text.

    Args:
        url: The absolute HTTP or HTTPS URL of the recipe webpage to fetch.

    Returns:
        A dictionary matching the FetchRecipeOutput schema containing the title, parsed text, status,
        and error/recovery details if applicable.
    """
    import ssl
    import urllib.request

    from bs4 import BeautifulSoup

    # 1. Strict Input Validation using Pydantic
    try:
        FetchRecipeInput(url=url)
    except ValidationError as ve:
        return FetchRecipeOutput(
            status="error",
            error=f"Input Validation Error: {ve!s}",
            recovery_instructions="Verify and double-check the parameter format. Ensure that 'url' is a properly structured string beginning with http:// or https://.",
        ).model_dump()

    # Setup SSL context that ignores certificate issues (helps with local or self-signed certs)
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
    }

    # 2. Network request with robust error handling and explicit recovery instructions
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, context=ctx, timeout=15) as response:
            html = response.read()
    except Exception as e:
        return FetchRecipeOutput(
            status="error",
            error=f"Network Error: Failed to fetch the URL: {e!s}",
            recovery_instructions="Verify that the URL is public and online. If the site continues to block requests, inform the user about the connection block and politely ask them to copy-paste the text content of the recipe directly into the chat.",
        ).model_dump()

    # 3. Parsed HTML content processing
    try:
        soup = BeautifulSoup(html, "html.parser")

        # Get title
        title = soup.title.string.strip() if soup.title else ""

        # Remove styling and scripting
        for script in soup(["script", "style", "nav", "header", "footer", "aside"]):
            script.extract()

        # Get text
        text = soup.get_text(separator="\n")

        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text_content = "\n".join(chunk for chunk in chunks if chunk)

        # 4. Strict Output Validation using Pydantic
        output = FetchRecipeOutput(
            status="success",
            title=title,
            text_content=text_content[:50000],  # Truncate to avoid context limits
        )
        return output.model_dump()

    except Exception as e:
        return FetchRecipeOutput(
            status="error",
            error=f"Parsing Error: Failed to parse content: {e!s}",
            recovery_instructions="The webpage format is highly custom or dynamic. Try to extract raw content from what is available, or fall back to requesting the user to paste the recipe contents directly.",
        ).model_dump()
