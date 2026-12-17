
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():

    # Locate the MCP server file
    server_file = Path(__file__).with_name("server.py")

    # Configure the server process
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_file)]
    )

    # Connect to the MCP server
    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            # Initialize connection
            await session.initialize()

            print("\nConnected to MCP Server")

            # Discover available tools
            response = await session.list_tools()

            print("\nAvailable MCP Tools:")

            for tool in response.tools:
                print(f"- {tool.name}: {tool.description}")

            # Invoke first tool
            print("\nChecking laptop status...")

            result = await session.call_tool(
                "check_device_status",
                {"device_id": "LAPTOP-101"}
            )

            for item in result.content:
                if hasattr(item, "text"):
                    print(item.text)

            # Invoke second tool
            print("\nCreating support ticket...")

            result = await session.call_tool(
                "create_ticket",
                {
                    "issue": "Laptop is not responding",
                    "priority": "High"
                }
            )

            for item in result.content:
                if hasattr(item, "text"):
                    print(item.text)


if __name__ == "__main__":
    asyncio.run(main())
