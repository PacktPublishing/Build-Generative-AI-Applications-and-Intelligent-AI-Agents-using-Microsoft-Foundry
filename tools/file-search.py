
import os
from pathlib import Path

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


def create_knowledge_base(client):
    """Create a demo policy document and upload it to a vector store."""

    policy_text = """
DEMO EMPLOYEE POLICY
This is fictional information created for a training demonstration.

1. Annual Leave
Employees receive 20 days of annual leave per calendar year.

2. Paternity Leave
Eligible employees receive 15 working days of paternity leave.

3. Remote Work
Employees may work remotely up to 2 days per week,
subject to manager approval.

4. Probation Period
New employees have a probation period of 6 months.

5. Learning Budget
Each employee has an annual learning budget of $1,200,
subject to company learning and reimbursement policies.
"""

    file_path = Path("demo_employee_policy.txt")
    file_path.write_text(policy_text, encoding="utf-8")

    print("\nCreating vector store...")

    vector_store = client.vector_stores.create(
        name="Demo Employee Policy"
    )

    print("Uploading and indexing policy document...")

    with file_path.open("rb") as file:
        client.vector_stores.files.upload_and_poll(
            vector_store_id=vector_store.id,
            file=file
        )

    print("Knowledge base is ready.")
    print(f"Vector store ID: {vector_store.id}")

    return vector_store.id


def get_response(client, model_name, prompt, vector_store_id):
    """Send a prompt using the Responses API with File Search."""

    result = client.responses.create(
        model=model_name,
        instructions=(
            "You are an employee policy assistant. "
            "Use File Search to answer questions based on the "
            "uploaded policy document. Do not invent policy details. "
            "If the answer is not in the document, say so."
        ),
        tools=[
            {
                "type": "file_search",
                "vector_store_ids": [vector_store_id]
            }
        ],
        input=prompt
    )

    search_used = any(
        item.type == "file_search_call"
        for item in result.output
    )

    if search_used:
        print("\n[File Search was used.]")
    else:
        print("\n[No File Search call was detected.]")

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

        print("Responses API - File Search Demo")

        vector_store_id = create_knowledge_base(client)

        print("\nAsk questions about the demo employee policy.")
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
                prompt,
                vector_store_id
            )

            print(f"\nAssistant: {answer}")

    except Exception as error:
        print(f"\nError: {error}")


if __name__ == "__main__":
    main()
