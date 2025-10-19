from pdf2image import convert_from_path
import tempfile

def convert_to_images(file_path):
    images = []
    with tempfile.TemporaryDirectory() as path:
        pages = convert_from_path(file_path, dpi=200, output_folder=path)
        for page in pages:
            images.append(page)
    return images  # list of PIL Images
