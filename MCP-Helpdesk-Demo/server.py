
from fastmcp import FastMCP

# Create MCP server
mcp = FastMCP("IT Helpdesk Server")


# Tool 1: Check device status
@mcp.tool()
def check_device_status(device_id: str) -> dict:
    """Check the current status of a laptop."""

    return {
        "device_id": device_id,
        "status": "Not responding",
        "last_seen": "10 minutes ago"
    }


# Tool 2: Create support ticket
@mcp.tool()
def create_ticket(issue: str, priority: str) -> dict:
    """Create a new IT support ticket."""

    return {
        "ticket_id": "INC-1045",
        "issue": issue,
        "priority": priority,
        "status": "Created"
    }


# Start MCP server
if __name__ == "__main__":
    mcp.run(show_banner=False)
