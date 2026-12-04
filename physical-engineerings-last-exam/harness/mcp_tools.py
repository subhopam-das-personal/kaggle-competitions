"""Task MCP servers exposed to the model through mcp_find / mcp_call.

Task containers may serve project applications (documents, spreadsheets, email,
CAD) over Streamable HTTP MCP. The harness discovers the tool catalogs and lets
the model search and call them without adding hundreds of function definitions
to every prompt.
"""

from __future__ import annotations

import json
from typing import Any

import taskbridge

MAX_MATCHES = 25
MAX_RESULT_CHARS = 20_000


class MCPServer:
    """One task MCP server and its discovered tool catalog."""

    def __init__(self, session, spec: dict[str, Any]):
        self.client = taskbridge.MCPClient(session, spec["url"], client="ple-harness")
        self.name = spec.get("name") or "mcp"
        self.tools: list[dict[str, Any]] = []

    async def start(self) -> None:
        await self.client.initialize()
        self.tools = await self.client.list_tools()

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        result = await self.client.call_tool(name, arguments)
        parts: list[str] = []
        content = result.get("content") if isinstance(result.get("content"), list) else []
        for item in content:
            kind = item.get("type") if isinstance(item, dict) else None
            if kind == "text":
                parts.append(str(item.get("text", "")))
            elif kind == "resource":
                parts.append(json.dumps(item.get("resource"))[:MAX_RESULT_CHARS])
            elif kind == "resource_link":
                parts.append(json.dumps(item)[:MAX_RESULT_CHARS])
            else:
                parts.append(f"[{kind or 'unknown'} content not shown]")
        if not parts and result.get("structuredContent") is not None:
            parts.append(json.dumps(result["structuredContent"]))
        text = "\n".join(parts) or "(no content)"
        if len(text) > MAX_RESULT_CHARS:
            half = MAX_RESULT_CHARS // 2
            text = f"{text[:half]}\n[... cut ...]\n{text[-half:]}"
        return f"error: {text}" if result.get("isError") else text


async def start_servers(session) -> list[MCPServer]:
    """Initialize every task MCP server; failures are logged, not fatal."""
    servers: list[MCPServer] = []
    for spec in getattr(session, "mcp_servers", []) or []:
        try:
            server = MCPServer(session, spec)
            await server.start()
            servers.append(server)
            await session.log(
                f"mcp {server.name}: {len(server.tools)} tools"
            )
        except Exception as exc:  # noqa: BLE001 - a broken server must not kill the task
            await session.log(f"mcp {spec.get('name')} failed: {type(exc).__name__}: {exc}")
    return servers


def tool_defs() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "mcp_find",
                "description": (
                    "Search the task's own MCP tools (documents, spreadsheets, email, "
                    "CAD, ...). Returns matching server/tool names, descriptions and "
                    "parameters. Call mcp_call to run one."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "A tool name or words describing what you need.",
                        }
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp_call",
                "description": "Run one of the task's own MCP tools.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "server": {"type": "string", "description": "Server name from mcp_find."},
                        "tool": {"type": "string", "description": "Tool name from mcp_find."},
                        "arguments": {
                            "type": "object",
                            "description": "Tool arguments (see mcp_find).",
                        },
                    },
                    "required": ["server", "tool"],
                },
            },
        },
    ]


def catalog_summary(servers: list[MCPServer]) -> str:
    if not servers:
        return "No task MCP servers."
    return "\n".join(
        f"- {s.name}: {len(s.tools)} tools (use mcp_find to search)" for s in servers
    )


async def find(servers: list[MCPServer], query: str) -> str:
    """Return matching MCP tool schemas as JSON."""
    q = (query or "").strip().lower()
    matches: list[dict[str, Any]] = []
    for server in servers:
        for tool in server.tools:
            name = str(tool.get("name", ""))
            desc = str(tool.get("description", ""))
            if not q or q in name.lower() or q in desc.lower():
                matches.append(
                    {
                        "server": server.name,
                        "tool": name,
                        "description": desc[:500],
                        "parameters": tool.get("inputSchema") or tool.get("input_schema"),
                    }
                )
            if len(matches) >= MAX_MATCHES:
                break
        if len(matches) >= MAX_MATCHES:
            break
    if not matches:
        return f"No MCP tools matched {query!r}. Servers: {catalog_summary(servers)}"
    return json.dumps({"matches": matches}, indent=2)[:MAX_RESULT_CHARS]


async def call(
    servers: list[MCPServer], server_name: str, tool: str, arguments: dict[str, Any] | None
) -> str:
    """Call one MCP tool; returns formatted text or an error string."""
    for server in servers:
        if server.name != server_name:
            continue
        names = {str(t.get("name")) for t in server.tools}
        if tool not in names:
            close = [n for n in names if tool.lower() in n.lower()][:10]
            return f"error: no tool {tool!r} on {server_name}; close matches: {close}"
        try:
            return await server.call(tool, arguments or {})
        except Exception as exc:  # noqa: BLE001
            return f"error: mcp_call {server_name}/{tool}: {type(exc).__name__}: {exc}"
    return f"error: no MCP server named {server_name!r}; servers: {[s.name for s in servers]}"
