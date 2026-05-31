import os
import json

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": []
            },
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }
    
    # Helper to add markdown cell
    def add_markdown(text_lines):
        notebook["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text_lines]
        })
        
    # Helper to add code cell
    def add_code(code_lines):
        notebook["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code_lines]
        })

    # 1. Introduction Cell
    add_markdown([
        "# Satellite-to-Map Image-to-Image Translation (Pix2Pix cGAN)",
        "### B.Tech Major Project - Academic & Implementation Workflow",
        "",
        "This Google Colab notebook implements a conditional Generative Adversarial Network (Pix2Pix) designed to translate multi-spectral satellite range & intensity composites directly into simplified 2D map vectors (roads and buildings).",
        "",
        "**GPU Accelerator is highly recommended!** Make sure you are using a GPU runtime: `Runtime -> Change runtime type -> T4 GPU`."
    ])

    # 2. Dependency Installation
    add_markdown([
        "## Step 1: Install Dependencies",
        "We install FastAPI for backend serving, PyTorch for Deep Learning, and Node.js `localtunnel` to expose our server through a public URL."
    ])
    add_code([
        "!pip install fastapi uvicorn python-multipart opencv-python-headless pillow requests matplotlib",
        "!npm install -g localtunnel"
    ])

    # 3. Create folder structures
    add_markdown([
        "## Step 2: Establish Project Directories"
    ])
    add_code([
        "!mkdir -p static/samples static/weights templates weights data"
    ])

    # 4. Read and embed model.py
    add_markdown(["## Step 3: Define PyTorch Model (`model.py`)"])
    with open("model.py", "r", encoding="utf-8") as f:
        model_code = ["%%writefile model.py"] + f.read().splitlines()
    add_code(model_code)

    # 5. Read and embed generate_samples.py
    add_markdown(["## Step 4: Define Synthetic Data Generator (`generate_samples.py`)"])
    with open("generate_samples.py", "r", encoding="utf-8") as f:
        gen_code = ["%%writefile generate_samples.py"] + f.read().splitlines()
    add_code(gen_code)

    # 6. Read and embed train.py
    add_markdown(["## Step 5: Define Training Loop Pipeline (`train.py`)"])
    with open("train.py", "r", encoding="utf-8") as f:
        train_code = ["%%writefile train.py"] + f.read().splitlines()
    add_code(train_code)

    # 7. Read and embed app.py
    add_markdown(["## Step 6: Define FastAPI Server Backend (`app.py`)"])
    with open("app.py", "r", encoding="utf-8") as f:
        app_code = ["%%writefile app.py"] + f.read().splitlines()
    add_code(app_code)

    # 8. Read and embed templates/index.html
    add_markdown(["## Step 7: Create HTML GUI template (`templates/index.html`)"])
    with open(os.path.join("templates", "index.html"), "r", encoding="utf-8") as f:
        html_code = ["%%writefile templates/index.html"] + f.read().splitlines()
    add_code(html_code)

    # 9. Read and embed static/style.css
    add_markdown(["## Step 8: Create CSS styling sheet (`static/style.css`)"])
    with open(os.path.join("static", "style.css"), "r", encoding="utf-8") as f:
        css_code = ["%%writefile static/style.css"] + f.read().splitlines()
    add_code(css_code)

    # 10. Read and embed static/app.js
    add_markdown(["## Step 9: Create JavaScript Client Controller (`static/app.js`)"])
    with open(os.path.join("static", "app.js"), "r", encoding="utf-8") as f:
        js_code = ["%%writefile static/app.js"] + f.read().splitlines()
    add_code(js_code)

    # 11. Generate datasets
    add_markdown([
        "## Step 10: Generate Synthetic Dataset",
        "We populate the dataset directories with satellite-map pairs for training and validation."
    ])
    add_code([
        "!python generate_samples.py"
    ])

    # 12. Run Webserver & Tunnel
    add_markdown([
        "## Step 11: Launch the Application & Expose via Localtunnel",
        "We run FastAPI backend using `uvicorn` in a background daemon subprocess, then invoke `npx localtunnel` to tunnel port 8000 out to a public browser tab.",
        "",
        "**INSTRUCTIONS:**",
        "1. Run the code block below.",
        "2. Copy the IP address printed by the first command.",
        "3. Click the `localtunnel` URL in the output.",
        "4. Paste the IP address in the localtunnel authorization input page and click Submit.",
        "5. The complete glassmorphic dashboard will load in a new tab! Enjoy real-time mapping."
    ])
    add_code([
        "# 1. Print the public IP of the Google Colab instance (needed to unlock localtunnel)",
        "print('Your Google Colab instance public IP is:')",
        "!curl ipv4.icanhazip.com",
        "print('========================================\\n')",
        "",
        "# 2. Launch Uvicorn server in a separate background process",
        "import subprocess",
        "import time",
        "import os",
        "",
        "# Ensure weight folders exist",
        "os.makedirs('weights', exist_ok=True)",
        "os.makedirs('static/samples', exist_ok=True)",
        "",
        "print('Starting FastAPI Server on Port 8000...')",
        "server_process = subprocess.Popen([",
        "    'uvicorn', 'app:app',",
        "    '--host', '0.0.0.0',",
        "    '--port', '8000'",
        "], stdout=subprocess.PIPE, stderr=subprocess.PIPE)",
        "",
        "time.sleep(4) # Allow server startup time",
        "print('FastAPI server running in background.')",
        "",
        "# 3. Open Localtunnel tunnel",
        "!npx localtunnel --port 8000"
    ])

    # Save to notebook JSON file
    with open("Satellite_to_Map_Colab.ipynb", "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
        
    print("Satellite_to_Map_Colab.ipynb generated successfully!")

if __name__ == "__main__":
    create_notebook()
