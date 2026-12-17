import os
import json

from dotenv import load_dotenv
from openai import OpenAI
from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)


def create_client(endpoint):
    """Create an authenticated OpenAI client using Entra ID."""

    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(),
        "https://ai.azure.com/.default"
    )

    return OpenAI(
        base_url=endpoint,
        api_key=token_provider
    )


# Sample application data.
# In a real application, this could be a database or an API.
orders = {
    "ORD-7842": {
        "status": "Shipped",
        "courier": "BlueDart",
        "tracking_number": "BD123456789",
        "expected_delivery": "2026-10-22"
    },
    "ORD-9125": {
        "status": "Processing",
        "courier": None,
        "tracking_number": None,
        "expected_delivery": None
    },
    "ORD-5631": {
        "status": "Delivered",
        "courier": "Delhivery",
        "tracking_number": "DL987654321",
        "expected_delivery": "2026-10-19"
    }
}


# 1. Define our custom Python function.
def get_order_status(order_id):
    """Retrieve order status and tracking information."""

    order = orders.get(order_id)

    if order is None:
        return {
            "found": False,
            "order_id": order_id,
            "message": "Order not found."
        }

    return {
        "found": True,
        "order_id": order_id,
        **order
    }


# 2. Describe the function to the model.
tools = [
    {
        "type": "function",
        "name": "get_order_status",
        "description": (
            "Retrieve the status, courier, tracking number, "
            "and expected delivery date for an order in the "
            "application's order records. Use this function "
            "whenever the user asks about a specific order."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order ID, such as ORD-7842"
                }
            },
            "required": ["order_id"],
            "additionalProperties": False
        },
        "strict": True
    }
]


def get_response(client, model_name, prompt):
    """Request a function call, execute it, and return the answer."""

    conversation = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    while True:
        response = client.responses.create(
            model=model_name,
            instructions=(
                "You are an order support assistant. "
                "For questions about a specific order, use the "
                "get_order_status function to retrieve its details. "
                "Do not guess or invent order information. "
                "If the function reports that an order was not found, "
                "tell the user that the order could not be found. "
                "Use only the returned order data when answering "
                "questions about order status and tracking."
            ),
            tools=tools,
            input=conversation
        )

        # Preserve the model's response, including function calls.
        conversation += response.output

        # Identify function calls requested by the model.
        function_calls = [
            item for item in response.output
            if item.type == "function_call"
        ]

        # If there are no function calls, return the final answer.
        if not function_calls:
            return response.output_text

        # 3. Execute each requested function in our application.
        for call in function_calls:

            if call.name == "get_order_status":
                arguments = json.loads(call.arguments)

                result = get_order_status(**arguments)

                print("\n--- Function Execution ---")
                print(f"Function name: {call.name}")
                print(f"Arguments: {call.arguments}")
                print(f"Function result: {json.dumps(result, indent=2)}")

                # 4. Return the function result to the model.
                conversation.append({
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": json.dumps(result)
                })


def main():
    load_dotenv()

    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    model_name = os.getenv("MODEL_DEPLOYMENT")

    if not endpoint or not model_name:
        print(
            "Configure AZURE_OPENAI_ENDPOINT and "
            "MODEL_DEPLOYMENT in your .env file."
        )
        return

    try:
        client = create_client(endpoint)

        print("Responses API - Function Calling Demo")
        print("Try: What is the status of order ORD-7842?")
        print("Try: Give me the tracking number for ORD-5631.")
        print("Try: Check order ORD-0000.")
        print("Type 'quit' to exit.")

        while True:
            prompt = input("\nEnter your request: ").strip()

            if prompt.lower() == "quit":
                print("Goodbye!")
                break

            if not prompt:
                print("Please enter a request.")
                continue

            answer = get_response(
                client,
                model_name,
                prompt
            )

            print(f"\nAssistant: {answer}")

    except Exception as error:
        print(f"\nError: {error}")


if __name__ == "__main__":
    main()