# Third-Party Licenses & Attributions

MovieMuter Pro is licensed under the **PolyForm Noncommercial License 1.0.0** (see [LICENSE](LICENSE)) — free for personal and non-commercial use only (no selling or commercial use).

`Required Notice: Copyright (c) 2026 Brandonworldwid (https://github.com/Brandonworldwid/MovieMuter)`

All bundled third-party Python and JavaScript dependencies remain under their own permissive licenses listed below.

---

## Core Python Dependencies

| Package | License | Project URL |
| :--- | :--- | :--- |
| **FastAPI** | MIT License | https://fastapi.tiangolo.com/ |
| **Uvicorn** | BSD-3-Clause License | https://www.uvicorn.org/ |
| **websockets** | BSD-3-Clause License | https://github.com/python-websockets/websockets |
| **Pydantic** | MIT License | https://docs.pydantic.dev/ |
| **pywebview** | BSD-3-Clause License | https://pywebview.flowrl.com/ |
| **pythonnet** | MIT License | https://github.com/pythonnet/pythonnet |
| **faster-whisper** | MIT License | https://github.com/SYSTRAN/faster-whisper |
| **CTranslate2** | MIT License | https://github.com/OpenNMT/CTranslate2 |
| **onnxruntime** | MIT License | https://github.com/microsoft/onnxruntime |
| **NumPy** | BSD-3-Clause License | https://numpy.org/ |
| **PyAV (`av`)** | BSD-3-Clause License | https://github.com/PyAV-Org/PyAV |
| **huggingface_hub** | Apache-2.0 License | https://github.com/huggingface/huggingface_hub |
| **hf_xet** | Apache-2.0 License | https://github.com/huggingface/xet-core |
| **tokenizers** | Apache-2.0 License | https://github.com/huggingface/tokenizers |
| **packaging** | Apache-2.0 / BSD-2-Clause | https://github.com/pypa/packaging |
| **PyInstaller** *(build)* | GPL-2.0 with Bootloader Exception | https://pyinstaller.org/ |

---

## Frontend JavaScript Dependencies

| Package | License | Project URL |
| :--- | :--- | :--- |
| **React & React DOM** | MIT License | https://react.dev/ |
| **Vite** | MIT License | https://vite.dev/ |
| **Tailwind CSS** | MIT License | https://tailwindcss.com/ |
| **wavesurfer.js** | BSD-3-Clause License | https://wavesurfer.xyz/ |
| **lucide-react** | ISC License | https://lucide.dev/ |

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
| **FFmpeg / FFprobe / FFplay** | GNU GPL v3.0 / LGPL v2.1+ | Installed separately by the user (e.g., via `winget install Gyan.FFmpeg`) and invoked as an external CLI process (not statically linked). https://ffmpeg.org/ |
| **NVIDIA CUDA & cuDNN Runtime Libraries** | NVIDIA Software License Agreement | Not committed to this repository. Optional GPU libraries are downloaded on demand from official PyPI NVIDIA wheels into `%LOCALAPPDATA%\MovieMuter\cuda_libs` solely for local CUDA acceleration on NVIDIA GPUs. |
| **Inno Setup** *(Windows installer compiler)* | Inno Setup License (Modified BSD) | https://jrsoftware.org/isinfo.php |
