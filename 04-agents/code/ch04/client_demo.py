"""The official SDK's client, talking to Kvartal's server over stdio.

    python -m ch04.client_demo           # the SDK server (ch04/server.py)
    python -m ch04.client_demo plain     # the hand-written server: the same client works
"""

from __future__ import annotations

import asyncio
import sys

from mcp import Client, StdioServerParameters


async def main(module: str) -> None:
    # The client starts the server as a subprocess; leaving the block shuts it down.
    server = StdioServerParameters(command=sys.executable, args=["-m", module])
    async with Client(server) as client:
        info = client.server_info
        print(f"connected to {info.name} {info.version}, protocol {client.protocol_version}")
        print(f"instructions: {client.instructions}")

        listed = await client.list_tools()
        for tool in listed.tools:
            required = tool.input_schema.get("required", [])
            print(f"tool {tool.name}: required {required}, all {list(tool.input_schema['properties'])}")

        result = await client.call_tool("get_metric", {"ticker": "NVK", "metric": "gross_margin", "period": "2026-Q3"})
        print("call ->", result.structured_content)

        bad = await client.call_tool("get_metric", {"ticker": "NVK", "metric": "gross_margin", "period": "2027-Q1"})
        print(f"bad call -> is_error={bad.is_error}: {bad.content[0].text}")

        if module == "ch04.plain_server":
            return  # the hand-written server has tools only

        resources = await client.list_resources()
        templates = await client.list_resource_templates()
        print("resources:", [r.uri for r in resources.resources], "| templates:", [t.uri_template for t in templates.resource_templates])
        read = await client.read_resource("kvartal://filings/NVK-2026Q3-call-02")
        print("read ->", read.contents[0].text.replace("\n\n", " | ")[:150], "...")

        prompts = await client.list_prompts()
        print("prompts:", [(p.name, [a.name for a in p.arguments]) for p in prompts.prompts])
        prompt = await client.get_prompt("quarter_review", {"ticker": "NVK", "period": "2026-Q3"})
        message = prompt.messages[0]
        print(f"prompt -> {message.role}: {message.content.text.splitlines()[0]}")


if __name__ == "__main__":
    asyncio.run(main("ch04.plain_server" if sys.argv[1:] == ["plain"] else "ch04.server"))
