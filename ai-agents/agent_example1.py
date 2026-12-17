
import os
import base64
from pathlib import Path

from dotenv import load_dotenv
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential


OUTPUT_DIR = Path("agent_outputs")
DEFAULT_AGENT_NAME = "Nexora-IT-Operations-Assistant"


def create_client(endpoint):
    """Create an authenticated Microsoft Foundry project client."""

    credential = DefaultAzureCredential()

    project_client = AIProjectClient(
        credential=credential,
        endpoint=endpoint
    )

    openai_client = project_client.get_openai_client()

    return project_client, openai_client


def get_output_path(filename):
    """Generate a unique path for saving output files."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    filename = Path(filename).name
    file_path = OUTPUT_DIR / filename

    name = Path(filename).stem
    extension = Path(filename).suffix

    counter = 1

    while file_path.exists():
        file_path = OUTPUT_DIR / f"{name}_{counter}{extension}"
        counter += 1

    return file_path


def save_file(content, filename):
    """Save generated content to a local file."""

    file_path = get_output_path(filename)

    with open(file_path, "wb") as file:
        file.write(content)

    return file_path


def save_image(image_data, filename):
    """Decode and save a generated image."""

    image_bytes = base64.b64decode(image_data)

    return save_file(image_bytes, filename)


def download_file(openai_client, annotation, downloaded_files):
    """Download a generated file from the Foundry container."""

    file_key = (annotation.container_id, annotation.file_id)

    if file_key in downloaded_files:
        return downloaded_files[file_key]

    file_content = openai_client.containers.files.content.retrieve(
        file_id=annotation.file_id,
        container_id=annotation.container_id
    )

    filename = annotation.filename or f"{annotation.file_id}.bin"

    file_path = save_file(file_content.read(), filename)

    downloaded_files[file_key] = file_path

    return file_path


def format_response(content_item, openai_client, downloaded_files):
    """Process file citations and replace them with local paths."""

    text = content_item.text or ""

    replacements = []
    referenced_files = set()

    for annotation in content_item.annotations or []:

        if getattr(annotation, "type", "") != "container_file_citation":
            continue

        file_path = download_file(
            openai_client,
            annotation,
            downloaded_files
        )

        replacement = f"{annotation.filename} (saved to {file_path})"

        referenced_files.add(file_path)

        start = getattr(annotation, "start_index", None)
        end = getattr(annotation, "end_index", None)

        if start is not None and end is not None:
            replacements.append((start, end, replacement))

        else:
            annotated_text = getattr(annotation, "text", "")

            if annotated_text:
                text = text.replace(annotated_text, replacement)

    for start, end, replacement in sorted(replacements, reverse=True):
        text = text[:start] + replacement + text[end:]

    return text, referenced_files


def get_agent_response(openai_client, conversation_id, agent):
    """Get a response from the configured Foundry agent."""

    return openai_client.responses.create(
        conversation=conversation_id,
        extra_body={
            "agent_reference": {
                "name": agent.name,
                "type": "agent_reference"
            }
        },
        input=""
    )


def display_response(response, openai_client):
    """Display agent responses and save generated files."""

    downloaded_files = {}
    referenced_files = set()

    handled_output = False
    image_count = 0

    if hasattr(response, "output") and response.output:

        for item in response.output:

            item_type = getattr(item, "type", "")

            if item_type == "message" and getattr(item, "content", None):

                for content_item in item.content:

                    if getattr(content_item, "type", "") != "output_text":
                        continue

                    answer, message_files = format_response(
                        content_item,
                        openai_client,
                        downloaded_files
                    )

                    referenced_files.update(message_files)

                    if answer:
                        print(f"\nAssistant: {answer}\n")
                        handled_output = True

            elif hasattr(item, "text") and item.text:

                print(f"\nAssistant: {item.text}\n")
                handled_output = True

            elif item_type == "image":

                image_count += 1
                filename = f"chart_{image_count}.png"

                if hasattr(item, "image") and hasattr(item.image, "data"):

                    file_path = save_image(
                        item.image.data,
                        filename
                    )

                    print(f"\nGenerated image saved to: {file_path}")

                else:
                    print("\nAgent generated an image.")

                handled_output = True

        # Display files that were downloaded but not shown in the response.

        for file_path in downloaded_files.values():

            if file_path not in referenced_files:

                print(f"\nGenerated file saved to: {file_path}")
                handled_output = True

    if not handled_output and getattr(response, "output_text", None):

        print(f"\nAssistant: {response.output_text}\n")


def main():

    load_dotenv()

    endpoint = os.getenv("PROJECT_ENDPOINT")
    agent_name = os.getenv("AGENT_NAME", DEFAULT_AGENT_NAME)

    if not endpoint:
        print("Error: PROJECT_ENDPOINT is missing from the .env file.")
        return

    try:

        print("\nConnecting to Microsoft Foundry...")

        project_client, openai_client = create_client(endpoint)

        print(f"Loading agent: {agent_name}")

        agent = project_client.agents.get(
            agent_name=agent_name
        )

        print(f"Connected to agent: {agent.name}")
        print(f"Agent ID: {agent.id}")

        # Start a new conversation.

        conversation = openai_client.conversations.create(items=[])

        print(f"\nConversation ID: {conversation.id}")

        print("\n" + "=" * 55)
        print("NEXORA IT OPERATIONS ASSISTANT")
        print("=" * 55)
        print("Ask questions or request assistance.")
        print("Type 'quit' to exit.")
        print("=" * 55)

        while True:

            prompt = input("\nYou: ").strip()

            if prompt.lower() in ["quit", "exit", "bye"]:
                print("\nGoodbye!")
                break

            if not prompt:
                print("Please enter a prompt.")
                continue

            # Add the user's message to the conversation.

            openai_client.conversations.items.create(
                conversation_id=conversation.id,
                items=[
                    {
                        "type": "message",
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            print("\n[Agent is processing your request...]")

            # Get and display the agent response.

            response = get_agent_response(
                openai_client,
                conversation.id,
                agent
            )

            display_response(response, openai_client)

    except Exception as error:

        print(f"\nError: {error}")


if __name__ == "__main__":

    print("Starting application...", flush=True)
    main()
