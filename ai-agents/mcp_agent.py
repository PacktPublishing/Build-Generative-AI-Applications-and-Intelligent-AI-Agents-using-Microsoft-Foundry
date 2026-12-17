
import os
import json

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import PromptAgentDefinition, MCPTool

from openai.types.responses.response_input_param import (
    McpApprovalResponse,
    ResponseInputParam,
)


# --------------------------------------------------
# 1. Load configuration
# --------------------------------------------------

load_dotenv()

PROJECT_ENDPOINT = os.getenv("PROJECT_ENDPOINT")
MODEL_DEPLOYMENT_NAME = os.getenv("MODEL_DEPLOYMENT_NAME")
AGENT_NAME = os.getenv(
    "AGENT_NAME", "Azure-Troubleshooting-Agent"
)

if not PROJECT_ENDPOINT or not MODEL_DEPLOYMENT_NAME:
    raise ValueError(
        "Please configure PROJECT_ENDPOINT and "
        "MODEL_DEPLOYMENT_NAME in the .env file."
    )


# --------------------------------------------------
# 2. Define the troubleshooting scenario
# --------------------------------------------------

USER_PROMPT = """
My Azure Container App deployment is failing with an
'Image pull failed' error.

Find the likely causes and provide step-by-step
troubleshooting instructions with official
Microsoft documentation links.
"""

# --------------------------------------------------
# 3. Connect to Microsoft Foundry
# --------------------------------------------------

with (
    DefaultAzureCredential() as credential,
    AIProjectClient(
        endpoint=PROJECT_ENDPOINT,
        credential=credential,
    ) as project_client,
    project_client.get_openai_client() as openai_client,
):

    print("\nConnected to Microsoft Foundry.")

    agent = None

    try:

        # ------------------------------------------
        # 4. Configure the Microsoft Learn MCP server
        # ------------------------------------------

        mcp_tool = MCPTool(
            server_label="microsoft-learn",
            server_url="https://learn.microsoft.com/api/mcp",
            require_approval="never",
            allowed_tools=[
                "microsoft_docs_search",
                "microsoft_docs_fetch"
            ],
        )

        print("Microsoft Learn MCP server configured.")

        # ------------------------------------------
        # 5. Create the Azure AI Agent
        # ------------------------------------------

        agent = project_client.agents.create_version(
            agent_name=AGENT_NAME,
            definition=PromptAgentDefinition(
                model=MODEL_DEPLOYMENT_NAME,
                instructions="""
                You are an Azure Cloud Troubleshooting Assistant.

                Help developers troubleshoot Azure deployment
                and configuration issues.

                Use the Microsoft Learn MCP tools to search
                and retrieve relevant official documentation.

                For every troubleshooting request:

                1. Identify the likely causes.
                2. Retrieve relevant Microsoft documentation.
                3. Explain the diagnostic checks.
                4. Provide practical step-by-step solutions.
                5. Include relevant official documentation links.

                Do not claim to have inspected the user's
                Azure subscription or resources.

                Clearly distinguish general guidance from
                checks that the user must perform.
                """,
                tools=[mcp_tool],
            ),
        )

        print(f"Agent created: {agent.name}")
        print(f"Agent version: {agent.version}")

        # ------------------------------------------
        # 6. Create a conversation
        # ------------------------------------------

        conversation = openai_client.conversations.create()

        print("\nConversation created.")

        # ------------------------------------------
        # 7. Send the user prompt to the agent
        # ------------------------------------------

        print("\nUser Prompt:")
        print(USER_PROMPT)

        response = openai_client.responses.create(
            conversation=conversation.id,
            input=USER_PROMPT,
            extra_body={
                "agent_reference": {
                    "name": agent.name,
                    "type": "agent_reference",
                }
            },
        )

        # ------------------------------------------
        # 8. Handle MCP approval requests
        # ------------------------------------------

        while True:

            approval_responses: ResponseInputParam = []

            for item in response.output:

                if item.type == "mcp_approval_request":

                    print("\nMCP TOOL APPROVAL REQUEST")
                    print("-------------------------")

                    print("Server:", item.server_label)
                    print("Tool:", getattr(item, "name", "Unknown"))

                    arguments = getattr(item, "arguments", None)

                    print(
                        "Arguments:",
                        json.dumps(
                            arguments,
                            indent=2,
                            default=str,
                        ),
                    )

                    # Ask for approval
                    decision = input(
                        "\nApprove this tool call? (y/n): "
                    ).strip().lower()

                    approved = (
                        decision == "y"
                        and item.server_label == "microsoft-learn"
                        and item.id is not None
                    )

                    if item.id:

                        approval_responses.append(
                            McpApprovalResponse(
                                type="mcp_approval_response",
                                approve=approved,
                                approval_request_id=item.id,
                            )
                        )

            # No more approval requests
            if not approval_responses:
                break

            print("\nSending approval decision to the agent...")

            # Continue the same response sequence
            response = openai_client.responses.create(
                input=approval_responses,
                previous_response_id=response.id,
                extra_body={
                    "agent_reference": {
                        "name": agent.name,
                        "type": "agent_reference",
                    }
                },
            )

        # ------------------------------------------
        # 9. Display final answer
        # ------------------------------------------

        print("\n" + "=" * 65)
        print("AZURE TROUBLESHOOTING AGENT RESPONSE")
        print("=" * 65)

        print(response.output_text)

    finally:

        # ------------------------------------------
        # 10. Clean up the temporary agent version
        # ------------------------------------------

        if agent is not None:

            project_client.agents.delete_version(
                agent_name=agent.name,
                agent_version=agent.version,
            )

            print("\nTemporary agent version deleted.")
