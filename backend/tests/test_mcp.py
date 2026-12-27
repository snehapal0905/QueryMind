"""The MCP server through a real in-memory MCP client."""
import anyio
import pytest

pytest.importorskip("mcp")


def run(fn, **kw):
    from mcp import Client

    from app.mcp_server import build

    async def main():
        async with Client(build(**kw)) as c:
            return await fn(c)
    return anyio.run(main)


def test_lists_tools_with_safety_hints(client, retail):
    async def go(c):
        return {t.name: t for t in (await c.list_tools()).tools}
    listed = run(go)
    assert listed["run_sql"].annotations.read_only_hint is True
    assert listed["train_model"].annotations.read_only_hint is False
    assert "delete_dataset" not in listed
    assert "sql" in listed["run_sql"].input_schema["required"]
    assert run(go, allow_execute=True)["delete_dataset"].annotations.destructive_hint is True


def test_call_error_resource_and_prompt(client, retail):
    async def go(c):
        good = await c.call_tool("run_sql", {"sql": "SELECT COUNT(*) AS n FROM retail_sales"})
        bad = await c.call_tool("run_sql", {"sql": "SELECT nope FROM retail_sales"})
        res = await c.read_resource("querymind://datasets")
        prompt = await c.get_prompt("analyze", {"dataset": "retail_sales"})
        return good, bad, res, prompt
    good, bad, res, prompt = run(go)
    assert good.structured_content["rows"] == [[20000]]
    assert bad.is_error and "nope" in bad.content[0].text
    assert "retail_sales" in res.contents[0].text and "retail_sales" in str(prompt.messages)
