# Third-Party Licenses & Attributions

MovieMuter Pro is licensed under the **GNU General Public License v3.0** (see [LICENSE](LICENSE)) and builds upon the following open-source libraries, AI models, and external tools.

---

## Core Python Dependencies

| Package | License | Project URL |
| :--- | :--- | :--- |
| **PyQt5** | GNU GPL v3.0 | https://www.riverbankcomputing.com/software/pyqt/ |
| **faster-whisper** | MIT License | https://github.com/SYSTRAN/faster-whisper |
| **CTranslate2** | MIT License | https://github.com/OpenNMT/CTranslate2 |
| **onnxruntime** | MIT License | https://github.com/microsoft/onnxruntime |
| **NumPy** | BSD-3-Clause License | https://numpy.org/ |
| **PyAV (`av`)** | BSD-3-Clause License | https://github.com/PyAV-Org/PyAV |
| **huggingface_hub** | Apache-2.0 License | https://github.com/huggingface/huggingface_hub |
| **tokenizers** | Apache-2.0 License | https://github.com/huggingface/tokenizers |
| **packaging** | Apache-2.0 / BSD-2-Clause | https://github.com/pypa/packaging |
| **PyInstaller** *(build)* | GPL-2.0 with Bootloader Exception | https://pyinstaller.org/ |

---

## Optional Runtime Dependencies & AI Models (Downloaded On Demand)

| Component | License | Source / Attribution |
| :--- | :--- | :--- |
| **OpenAI Whisper Models** (`base.en`, `medium.en`, `large-v3`, `large-v3-turbo`) | MIT License | OpenAI / SYSTRAN / Hugging Face Hub (`Systran/faster-whisper-*`, `deepdml/faster-whisper-large-v3-turbo-ct2`) |
| **Silero VAD** *(bundled in `faster-whisper`)* | MIT License | https://github.com/snakers4/silero-vad |
| **Meta Demucs / HTDemucs** (`demucs==4.1.0`, `955717e8.safetensors`) | MIT License | Meta Platforms, Inc. / Alexandre Défossez — https://github.com/adefossez/demucs & `adefossez/HTDemucs` |
| **PyTorch & torchaudio** | BSD-3-Clause License | https://pytorch.org/ |
| **safetensors** | Apache-2.0 License | https://github.com/huggingface/safetensors |
| **SciPy** | BSD-3-Clause License | https://scipy.org/ |

---

## External Tools & Proprietary GPU Libraries

| Component | License | Notes |
| :--- | :--- | :--- |
| **FFmpeg / FFprobe / FFplay** | GNU GPL v3.0 / LGPL v2.1+ | Installed separately by the user (e.g., via `winget install Gyan.FFmpeg`) and invoked as an external CLI process. https://ffmpeg.org/ |
| **NVIDIA CUDA & cuDNN Runtime Libraries** | NVIDIA Software License Agreement | Not committed to this repository. Optional GPU libraries are installed locally by the user into `%LOCALAPPDATA%\MovieMuter\cuda_libs` solely for local CUDA acceleration on NVIDIA GPUs. |
| **Inno Setup** *(Windows installer compiler)* | Inno Setup License (Modified BSD) | https://jrsoftware.org/isinfo.php |
