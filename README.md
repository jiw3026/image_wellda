# image_wellda — Recipe image generation prototype

A small prototype from the **Daewoong AI Scholarship project (2023.12–2024.05)**, a team project on diet recommendation and recipe generation to support recipe work at Daewoong's *Wellda* service.
This repository holds the image-generation piece: a Gradio interface that turns a recipe prompt into dish images with Stable Diffusion.

## Contents

| File | What it is |
|---|---|
| `app_1.5.py` | Gradio front end adapted from the public Stable Diffusion v1.5 demo (prompt → 4 images, safety word filter) |
| `app.py` | Minimal launcher |
| `requirements (1).txt`, `requirements_1.5.txt` | Dependencies (`diffusers`, `transformers`, `torch`, `accelerate`, `xformers`) |

## Notes

- The UI code is based on Stability AI's public Stable Diffusion demo; credit for that interface belongs to its authors.
- The app expects an image-generation backend URL in the `JAX_BACKEND_URL` environment variable and a GPU.
- Company data from the project is not included here.
