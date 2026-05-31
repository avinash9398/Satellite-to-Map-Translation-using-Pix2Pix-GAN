$notebook = @{
    cells = @()
    metadata = @{
        accelerator = "GPU"
        colab = @{
            gpuType = "T4"
            provenance = @()
        }
        kernelspec = @{
            display_name = "Python 3 (ipykernel)"
            language = "python"
            name = "python3"
        }
        language_info = @{
            name = "python"
        }
    }
    nbformat = 4
    nbformat_minor = 0
}

function Add-Markdown ($lines) {
    $cell = @{
        cell_type = "markdown"
        metadata = @{}
        source = @($lines | ForEach-Object { $_ + "`n" })
    }
    $notebook.cells += $cell
}

function Add-Code ($lines) {
    $cell = @{
        cell_type = "code"
        execution_count = $null
        metadata = @{}
        outputs = @()
        source = @($lines | ForEach-Object { $_ + "`n" })
    }
    $notebook.cells += $cell
}

# 1. Introduction
Add-Markdown @(
    "# Satellite-to-Map Image-to-Image Translation (Pix2Pix cGAN)",
    "### B.Tech Major Project - Academic & Implementation Workflow",
    "",
    "This Google Colab notebook implements a conditional Generative Adversarial Network (Pix2Pix) designed to translate multi-spectral satellite range & intensity composites directly into simplified 2D map vectors (roads and buildings).",
    "",
    "**GPU Accelerator is highly recommended!** Make sure you are using a GPU runtime: `Runtime -> Change runtime type -> T4 GPU`."
)

# 2. Dependency Installation
Add-Markdown @(
    "## Step 1: Install Dependencies",
    "We install FastAPI for backend serving, PyTorch for Deep Learning, and Node.js `localtunnel` to expose our server through a public URL."
)
Add-Code @(
    "!pip install fastapi uvicorn python-multipart opencv-python-headless pillow requests matplotlib",
    "!npm install -g localtunnel"
)

# 3. Create folder structures
Add-Markdown @(
    "## Step 2: Establish Project Directories"
)
Add-Code @(
    "!mkdir -p static/samples static/weights templates weights data"
)

# 4. Read model.py
Add-Markdown @("## Step 3: Define PyTorch Model (`model.py`) ")
$modelLines = @("%%writefile model.py") + @(Get-Content "model.py")
Add-Code $modelLines

# 5. Read generate_samples.py
Add-Markdown @("## Step 4: Define Synthetic Data Generator (`generate_samples.py`) ")
$genLines = @("%%writefile generate_samples.py") + @(Get-Content "generate_samples.py")
Add-Code $genLines

# 6. Read train.py
Add-Markdown @("## Step 5: Define Training Loop Pipeline (`train.py`) ")
$trainLines = @("%%writefile train.py") + @(Get-Content "train.py")
Add-Code $trainLines

# 7. Read app.py
Add-Markdown @("## Step 6: Define FastAPI Server Backend (`app.py`) ")
$appLines = @("%%writefile app.py") + @(Get-Content "app.py")
Add-Code $appLines

# 8. Read templates/index.html
Add-Markdown @("## Step 7: Create HTML GUI template (`templates/index.html`) ")
$htmlLines = @("%%writefile templates/index.html") + @(Get-Content "templates/index.html")
Add-Code $htmlLines

# 9. Read static/style.css
Add-Markdown @("## Step 8: Create CSS styling sheet (`static/style.css`) ")
$cssLines = @("%%writefile static/style.css") + @(Get-Content "static/style.css")
Add-Code $cssLines

# 10. Read static/app.js
Add-Markdown @("## Step 9: Create JavaScript Client Controller (`static/app.js`) ")
$jsLines = @("%%writefile static/app.js") + @(Get-Content "static/app.js")
Add-Code $jsLines

# 11. Generate datasets
Add-Markdown @(
    "## Step 10: Generate Synthetic Dataset",
    "We populate the dataset directories with satellite-map pairs for training and validation."
)
Add-Code @(
    "!python generate_samples.py"
)

# 12. Run Webserver & Tunnel
Add-Markdown @(
    "## Step 11: Launch the Application & Expose via Localtunnel",
    "We run FastAPI backend using `uvicorn` in a background daemon subprocess, then invoke `npx localtunnel` to tunnel port 8000 out to a public browser tab.",
    "",
    "**INSTRUCTIONS:**",
    "1. Run the code block below.",
    "2. Copy the IP address printed by the first command.",
    "3. Click the `localtunnel` URL in the output.",
    "4. Paste the IP address in the localtunnel authorization input page and click Submit.",
    "5. The complete glassmorphic dashboard will load in a new tab! Enjoy real-time mapping."
)
Add-Code @(
    "# 1. Print the public IP of the Google Colab instance (needed to unlock localtunnel)",
    "print('Your Google Colab instance public IP is:')",
    "!curl ipv4.icanhazip.com",
    "print('========================================\n')",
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
)

# Convert to JSON with high depth to prevent truncation of nested objects
$jsonStr = ConvertTo-Json $notebook -Depth 100
[System.IO.File]::WriteAllText("Satellite_to_Map_Colab.ipynb", $jsonStr, [System.Text.Encoding]::UTF8)
Write-Output "Successfully compiled Satellite_to_Map_Colab.ipynb"
