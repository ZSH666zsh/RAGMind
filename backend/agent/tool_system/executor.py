import inspect
from .registry import TOOL_REGISTRY


async def execute_tool(tool_name: str, args: dict) -> dict:
    tool = TOOL_REGISTRY.get(tool_name)

    if tool is None:
        return {
            "ok": False,
            "error": f"Unknown tool: {tool_name}",
            "data": None,
        }

    try:
        result = tool(**args)

        if inspect.isawaitable(result):
            result = await result

        return {
            "ok": True,
            "error": None,
            "data": result,
        }

    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
            "data": None,
        }