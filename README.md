<!-- SECOURSES:START -->
<div align="center">

# HunyuanImage 2.1 App: Native 2K AI Images With a Refiner

**Generate 2048 pixel images from text with Tencent HunyuanImage 2.1 in the SECourses Gradio app, with prompt enhancement and refining of your own pictures.**

<a href="https://www.patreon.com/posts/138531984"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="HunyuanImage 2.1 Gradio App: 1-Click Install for Windows &amp; Cloud"></a>
<a href="https://furkangozukara.com/apps/hunyuanimage-2-1-gradio-app-1-click-install-for-windows-cloud/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=dNeA5mJ36hA"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **Made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[HunyuanImage 2.1 Gradio App: 1-Click Install for Windows & Cloud](https://www.patreon.com/posts/138531984)**
>
> Not a member, or want to use it in another way? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Built on: [Tencent-Hunyuan/HunyuanImage-2.1](https://github.com/Tencent-Hunyuan/HunyuanImage-2.1)

HunyuanImage 2.1 is Tencent's text to image model for native 2K pictures. This repository holds the SECourses app for it, built on the official pipeline, with one page for generation, one for prompt enhancement and one for refining.

The model is large: our post asks for a GPU with 80 GB of VRAM, such as an RTX 6000 PRO, A100 or H100. The Patreon zip therefore has installers for RunPod and Massed Compute next to the one for Windows, and the tutorial shows how to rent such a machine.

## What you get

- Regular model with 50 steps for quality, and a distilled model with 8 steps that needs about 5 seconds per image on an RTX 6000 PRO
- Refiner that saves the picture before and after the extra pass
- Image Refinement tab for pictures that you already have, with automatic cropping to the target format
- Prompt enhancement by a language model, automatic or by hand
- One prompt per line for a series, several images per prompt, and wide formats such as 2560x1440
- Saved configurations, and the settings stored with every image
- A downloader that resumes and checks the model files

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=dNeA5mJ36hA"><img src="https://img.youtube.com/vi/dNeA5mJ36hA/maxresdefault.jpg" width="100%" alt="Hunyuan Image 2.1 Pro Gradio App: Every Feature of Tencent&#x27;s 2K Image Model Explained"></a><br><a href="https://www.youtube.com/watch?v=dNeA5mJ36hA"><b>Hunyuan Image 2.1 Pro Gradio App: Every Feature of Tencent&#x27;s 2K Image Model Explained</b></a><br><a href="https://furkangozukara.com/videos/native-2k-ai-images-from-tencent-s-hunyuan-image-2-1-full-setup-and/">Chapters, notes and transcript</a></td>
</tr>
</table>

## 🖼️ App screenshots

<img width="100%" alt="HunyuanImage 2.1 Gradio app with model choice, prompt, size, refiner and saved configurations" src="https://github.com/user-attachments/assets/11888218-6ff6-4142-b32c-7050c0e0e98d" />

<img width="100%" alt="Files of the HunyuanImage 2.1 installer zip for Windows, RunPod and Massed Compute" src="https://github.com/user-attachments/assets/111585ca-e34a-4733-abdd-6e1c796d227a" />

## 🎨 Images made with the app

<table>
<tr>
<td width="50%"><img width="100%" alt="Chef in a restaurant kitchen holding a red SECourses cloth, made with HunyuanImage 2.1" src="https://github.com/user-attachments/assets/ac1dae9a-78e3-4507-9c37-de5a4d46a275" /></td>
<td width="50%"><img width="100%" alt="Gorilla with glowing eyes holding a red banner with the words Hunyuan Image 2.1" src="https://github.com/user-attachments/assets/5b804bc0-1fac-4bc7-a32a-8ac754b0391e" /></td>
</tr>
<tr>
<td width="50%"><img width="100%" alt="Old man with a long beard and a hat holding a dark red SECourses cloth, made with HunyuanImage 2.1" src="https://github.com/user-attachments/assets/cd55220e-deb4-4917-a760-b9ac8130e99a" /></td>
<td width="50%"><img width="100%" alt="Wolf with orange eyes holding a red banner with the words Hunyuan Image 2.1" src="https://github.com/user-attachments/assets/abe4baff-3324-4971-8b46-46283a50897d" /></td>
</tr>
</table>

## 📂 What is in this repository

| File or folder | Purpose |
| --- | --- |
| `secourses_app.py` | The SECourses app with the generation, prompt enhancement and refinement tabs |
| `official_app.py` | The official demo app |
| `hyimage/` | Pipeline, models, text encoder, VAE, refiner and prompt enhancer code |
| `configs/` | Ready configurations for the regular and the distilled model |

## 🚀 How to start

1. Watch the [full tutorial](https://youtu.be/dNeA5mJ36hA), which covers Windows, Massed Compute and RunPod.
2. Download the zip from [Patreon](https://www.patreon.com/posts/138531984).
3. On a cloud machine follow the instruction file for your provider. On Windows run `Windows_Install_or_Update.bat`, then `Windows_Start_App.bat`.
4. If a model file is missing, run `Windows_Fix_Model_Download.bat`. It keeps complete files and downloads the rest.

## 📖 Guides on furkangozukara.com

- [HunyuanImage 2.1 Gradio App: 1-Click Install for Windows & Cloud](https://furkangozukara.com/apps/hunyuanimage-2-1-gradio-app-1-click-install-for-windows-cloud/): Tencent HunyuanImage 2.1 text-to-image app with a refiner and image refinement tab; the distilled model makes an image in about 5 seconds on an RTX 6000 PRO.
- [Best Local AI Image Model 2026: 6 Tested on Text, Edits and VRAM](https://furkangozukara.com/guides/best-local-ai-image-model/): Six open image models on 11 poster and photo-edit jobs: seconds, peaks, text errors, side-by-side outputs, a pick per GPU from 8 to 32 GB, free ComfyUI steps.
- [AI Image Generation and Editing Apps](https://furkangozukara.com/topics/ai-image/): Text-to-image and image editing apps and guides: Qwen Image, FLUX, HiDream, SANA, Forge, Automatic1111, InstantID, IC-Light, background removal and more.
- [RunPod vs Massed Compute vs SimplePod for AI Compared](https://furkangozukara.com/guides/runpod-vs-massed-compute-vs-simplepod/): RunPod vs Massed Compute vs SimplePod for AI compared on hourly GPU prices, storage, disk speed and reliability, and how 1-click AI installers run on each.
- [Ideogram 4.6 Dev: Local Setup, VRAM by GPU and Tested Speeds](https://furkangozukara.com/guides/ideogram-4-6-dev-local-setup-vram-speeds/): Run Ideogram 4.6 Dev locally: the right ComfyUI template, SwarmUI steps, what fits 8, 16 and 24 GB GPUs, and RTX 5090 timings with exact settings.

## 🧩 Related SECourses apps and posts

- **[Hunyuan Image 2.1 Full Tutorial: 1-Click Local & Cloud Install](https://www.patreon.com/posts/138625903)**: Tencent Hunyuan Image 2.1 tutorial: install our Gradio app in 1 click and make 2560x1440 images with prompt auto-enhance and an 8-step refiner. ([guide](https://furkangozukara.com/apps/hunyuan-image-2-1-full-tutorial-1-click-local-cloud-install/))
- **[SwarmUI Auto Installer & Ultimate Image and Video Model Downloader](https://www.patreon.com/posts/114517862)**: SwarmUI auto installer with extensions plus a unified AI models downloader for SwarmUI, ComfyUI, Automatic1111 and Forge, with 105 ready SwarmUI presets. ([guide](https://furkangozukara.com/apps/swarmui-auto-installer-ultimate-image-and-video-model-downloader/))
- **[ComfyUI Auto Installer: 1-Click Windows, Linux & Cloud With Presets](https://www.patreon.com/posts/105023709)**: ComfyUI auto installer that sets up Sage Attention, Triton, xFormers and Flash Attention in one click, with ready presets for image, video and lip sync models. ([guide](https://furkangozukara.com/apps/comfyui-auto-installer-1-click-windows-linux-cloud-with-presets/))
- **[SECourses Upscaler Pro: SeedVR2 & FlashVSR+ Video and Image Upscaler](https://www.patreon.com/posts/150202809)**: SECourses Upscaler Pro turns low-resolution videos and images into sharp 1080p, 2K and 4K results with nine AI engines in one standalone app. ([guide](https://furkangozukara.com/apps/secourses-upscaler-pro-seedvr2-flashvsr-video-and-image-upscaler/))

## ❓ Questions and answers

**Where can I download the HunyuanImage 2.1 app?**

The installer zip is attached to the [HunyuanImage 2.1 post on Patreon](https://www.patreon.com/posts/138531984).

**How much VRAM does HunyuanImage 2.1 need in this app?**

Plan for 80 GB. We recommend a cloud GPU such as the RTX 6000 PRO with 96 GB.

**Should I use the regular or the distilled model?**

Use the distilled model for quick drafts and the regular one for final pictures. The distilled model needs only 8 steps, but its quality is lower.

**Is there an image model for a normal gaming GPU?**

Yes. Our [comparison of six local image models](https://furkangozukara.com/guides/best-local-ai-image-model/) lists their VRAM needs, and the [SwarmUI installer](https://www.patreon.com/posts/114517862) downloads models and brings ready presets.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->
