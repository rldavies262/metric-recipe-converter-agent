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

def fetch_recipe_webpage(url: str) -> dict:
    """Fetches the webpage content at the specified URL and returns the title and main text content.

    Args:
        url: The absolute HTTP or HTTPS URL of the recipe webpage to fetch.

    Returns:
        A dictionary containing the 'title' and 'text_content' of the webpage,
        or an 'error' key if the fetch failed.
    """
    import urllib.request
    import ssl
    from bs4 import BeautifulSoup

    # Setup SSL context that ignores certificate issues (helps with local or self-signed certs)
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
    }

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, context=ctx, timeout=15) as response:
            html = response.read()
    except Exception as e:
        return {"error": f"Failed to fetch the URL: {str(e)}"}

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

        return {
            "title": title,
            "text_content": text_content[:50000],  # Truncate to avoid context limit
        }
    except Exception as e:
        return {"error": f"Failed to parse the webpage content: {str(e)}"}
