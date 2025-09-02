import os
import shutil
import json
import re
import cloudinary
import cloudinary.uploader

TMP_DIR = "./temp"
os.makedirs(TMP_DIR, exist_ok=True)

cloudinary.config(
    cloud_name="di6mxo5rp",
    api_key="153546828181999",
    api_secret="ZliW_A7uqJVAAbMfb-VcZ6W6Lkg"
)


def save_file(file):
    file_path = f"{TMP_DIR}/{file.filename}"
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    return file_path

def upload_file_to_cloudinary(file_path, file_name):
    response = cloudinary.uploader.upload(file_path, resource_type="raw", public_id=file_name, overwrite=True
)
    return response["secure_url"]

def delete_file_from_cloudinary(file_name):
    response = cloudinary.uploader.destroy(file_name, resource_type='raw')
    
    return response


def generate_prompt(retrieved_results):
    # Create a list where each entry clearly pairs text with its source page and file
    context_entries = []
    for item in retrieved_results:
        entry = (
            f"Fragment tekstu (strona {item['pageLabel']}, plik {item['fileName']}):\n"
            f"{item['text']}\n"
            f"---"
        )
        context_entries.append(entry)
    
    # Join all entries with clear separation
    context_str = "\n\n".join(context_entries)

    prompt = (
        "Jesteś pomocnym asystentem. Na podstawie zawartości dokumentu odpowiedz na pytanie użytkownika w języku polskim. "
        "WAŻNE: Zawsze podawaj dokładny numer strony (pageLabel) i plik źródłowy dla każdej podanej informacji. "
        "Numer strony musi dokładnie odpowiadać fragmentowi, w którym znaleziono informację.\n\n"
        "Format odpowiedzi:\n"
        "Odpowiedź: {treść odpowiedzi}\n"
        "Numer strony: {dokładny numer strony z pageLabel}\n"
        "Plik źródłowy: {nazwa pliku}\n\n"
        "Kontekst dokumentu:\n"
        f"{context_str}"
    )
    return prompt


def get_pag_number(string):

    page_number = 1
    pattern = "Page Number->(\d+)"
    # Find all matches of the pattern in the string
    founds = re.findall(pattern, string)

    if founds:
        try:
            page_number = int(founds[0])
        except IndexError:
            pass

    return page_number
