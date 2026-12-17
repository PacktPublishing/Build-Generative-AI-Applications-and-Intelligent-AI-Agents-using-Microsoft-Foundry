
import os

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


def get_response(client, model_name, prompt):
    """Send a prompt using the Responses API with Web Search."""

    result = client.responses.create(
        model=model_name,
        instructions=(
            "You are a helpful research assistant. "
            "Use web search to find current and relevant information. "
            "Summarize the findings clearly and include source citations."
        ),
        tools=[
            {
                "type": "web_search"
            }
        ],
        input=prompt
    )

    # Confirm whether Web Search was actually invoked.
    search_used = False

    for item in result.output:
        if item.type == "web_search_call":
            search_used = True
            break

    if search_used:
        print("\n[Web Search was used to answer this question.]")
    else:
        print("\n[The model did not invoke Web Search for this request.]")

    return result.output_text


def main():

    load_dotenv()

    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    model_name = os.getenv("MODEL_DEPLOYMENT")

    if not endpoint or not model_name:
        print(
            "Please configure AZURE_OPENAI_ENDPOINT "
            "and MODEL_DEPLOYMENT in your .env file."
        )
        return

    try:
        client = create_client(endpoint)

        print("Responses API - Web Search Demo")
        print("Type 'quit' to exit.")

        while True:
            prompt = input(
                '\nEnter a prompt (or type "quit" to exit): '
            )

            if prompt.strip().lower() == "quit":
                print("Goodbye!")
                break

            if not prompt.strip():
                print("Please enter a prompt.")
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
