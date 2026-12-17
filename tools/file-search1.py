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


def create_knowledge_base(client, pdf_path):
    """Upload a PDF and index it in a vector store."""

    vector_store = client.vector_stores.create(
        name="PDF Knowledge Base"
    )

    print("\nUploading and indexing PDF...")

    with open(pdf_path, "rb") as pdf_file:
        file_batch = client.vector_stores.file_batches.upload_and_poll(
            vector_store_id=vector_store.id,
            files=[pdf_file]
        )

    counts = file_batch.file_counts

    print(f"Files completed: {counts.completed}")
    print(f"Files failed: {counts.failed}")

    if counts.failed or counts.completed != 1:
        raise RuntimeError(
            "PDF upload or indexing did not complete successfully."
        )

    print("PDF indexed successfully.")
    print(f"Vector store ID: {vector_store.id}")

    return vector_store.id


def get_response(client, model_name, prompt, vector_store_id):
    """Answer a question using File Search."""

    result = client.responses.create(
        model=model_name,
        instructions=(
            "You are a helpful document assistant. "
            "Use File Search to answer questions based on the uploaded PDF. "
            "Do not invent information. If the answer is not in the document, "
            "clearly say that you could not find it."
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

    # Locate the PDF in the same directory as this script.
    script_dir = Path(__file__).resolve().parent
    pdf_path = script_dir / "employee_handbook_sample.pdf"

    if not pdf_path.is_file():
        print(f"PDF file not found: {pdf_path}")
        print(
            "Place employee_handbook_sample.pdf "
            "in the same folder as this Python script."
        )
        return

    try:
        client = create_client(endpoint)

        print("\nResponses API - File Search Demo")
        print(f"PDF: {pdf_path.name}")

        vector_store_id = create_knowledge_base(
            client,
            pdf_path
        )

        print("\nAsk questions about your PDF.")
        print("Each question is handled independently.")
        print("Type 'quit' to exit.")

        while True:
            prompt = input(
                '\nEnter a prompt (or type "quit" to exit): '
            ).strip()

            if prompt.lower() == "quit":
                print("Goodbye!")
                break

            if not prompt:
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