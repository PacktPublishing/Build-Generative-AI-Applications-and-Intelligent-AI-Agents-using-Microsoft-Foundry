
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


def get_response(client, model_name, prompt):
    """Call the Responses API with Code Interpreter."""

    result = client.responses.create(
        model=model_name,
        instructions=(
            "You are a helpful data analyst. "
            "Use Code Interpreter to execute Python code when needed. "
            "When asked to create files, actually create them using Python "
            "and make the generated files available in your response."
        ),
        tools=[
            {
                "type": "code_interpreter",
                "container": {"type": "auto"}
            }
        ],
        input=prompt
    )

    # Create a local folder for generated files.
    output_dir = Path("downloads")
    output_dir.mkdir(exist_ok=True)

    downloaded_files = []

    # Inspect the response for generated container files.
    for item in result.output:
        if item.type != "message":
            continue

        for content in item.content:
            annotations = getattr(content, "annotations", []) or []

            for annotation in annotations:
                if getattr(annotation, "type", "") != "container_file_citation":
                    continue

                file_id = getattr(annotation, "file_id", None)
                container_id = getattr(annotation, "container_id", None)
                filename = getattr(annotation, "filename", None)

                if not file_id or not container_id or not filename:
                    continue

                file_content = client.containers.files.content.retrieve(
                    container_id=container_id,
                    file_id=file_id
                )

                output_path = output_dir / Path(filename).name
                output_path.write_bytes(file_content.read())

                downloaded_files.append(output_path.resolve())
                print(f"\nFile saved: {output_path.resolve()}")

    if not downloaded_files:
        print(
            "\nNo downloadable file references were found in the response."
        )

    return result.output_text


def main():
    load_dotenv()

    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    model_name = os.getenv("MODEL_DEPLOYMENT")

    if not endpoint or not model_name:
        print(
            "Please configure AZURE_OPENAI_ENDPOINT and MODEL_DEPLOYMENT "
            "in your .env file."
        )
        return

    try:
        client = create_client(endpoint)

        print("Responses API - Code Interpreter Demo")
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
