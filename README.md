<div align="center">

# 🔬 Awesome WSI: Everything about Computational Pathology

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square)](http://makeapullrequest.com)
[![Last Update](https://img.shields.io/badge/Last%20Update-May%202026-blue.svg)](https://github.com/BearCleverProud/AwesomeWSI)
[![DOI](https://img.shields.io/badge/DOI-10.24963%2Fijcai.2025%2F1193-blue.svg)](https://doi.org/10.24963/ijcai.2025/1193)
[![Website](https://img.shields.io/badge/Website-Open%20Awesome%20WSI-0f766e.svg?style=for-the-badge)](https://bearcleverproud.github.io/AwesomeWSI/)

*A Comprehensive Collection of Whole Slide Image Analysis and Pathology Foundation Models*

[🌐 Website](https://bearcleverproud.github.io/AwesomeWSI/) • [📖 Our Survey](#-our-survey) • [📚 Curated Papers](#-curated-papers) • [🔧 Toolboxes](#-useful-toolboxes) • [📊 Datasets](#-datasets) • [🏆 Benchmarks](#-benchmarks)

</div>

---

<div align="center">

## 🌐 Website

### [Open the Awesome WSI Website](https://bearcleverproud.github.io/AwesomeWSI/)

Interactive survey companion for pathology foundation models, evaluation tasks, curated papers, toolboxes, datasets, and benchmarks.

</div>

---

## 📋 Table of Contents

- [🆕 Latest Updates](#-latest-updates)
- [🌐 Website](#-website)
- [🎯 Overview](#-overview)
- [📑 Our Survey](#-our-survey)
- [📚 Curated Papers](#-curated-papers)
- [🔧 Useful Toolboxes](#-useful-toolboxes)
- [📊 Datasets](#-datasets)
- [🏆 Benchmarks](#-benchmarks)
- [📄 Citation](#-citation)

---

## 🆕 Latest Updates

<div align="center">

## 📈 Latest Updates & Milestones

| 📅 **Timeline** | 🎉 **What's New** |
|:---------------:|:------------------|
| **🔔 May 2026** | **Interactive Website Added!** 🌐<br/>A static website is now included for browsing the survey companion, foundation model explorer, evaluation matrix, curated papers, toolboxes, datasets, and benchmarks. Open it here: [🌐 Awesome WSI Website](https://bearcleverproud.github.io/AwesomeWSI/). |
| **🔔 May 2026** | **Structured Data, Resources, and Official Links Updated!** 📄<br/>The survey citation now links to the official IJCAI proceedings page, PDF, and DOI. The Toolboxes, Datasets, and Benchmarks sections have been expanded with verified resources and migrated to structured JSON, together with the core tables and curated papers, so the README can be rendered consistently from data sources. Conference placeholders for upcoming curated paper sections have also been prepared. |
| **🔔 Oct 2025** | **Toolboxes, Datasets, Benchmarks Online!** 📑<br/>The rest of the planned contents are online, available in [🔧 Useful Toolboxes](#-useful-toolboxes), [📊 Datasets](#-datasets), and [🏆 Benchmarks](#-benchmarks)! Check them out as we will update them regularly!|
| **🔔 July 2025** | **Curated Papers Online!** 📑<br/>The curated paper section is online, and available in [📚 Curated Papers](#-curated-papers). More papers are coming and check it out!|
| **🌟 June 2025** | **Survey Materials Organized!** 📑<br/>All materials related to our comprehensive survey have been carefully organized and are now available in [📑 Our Survey](#-our-survey). More exciting updates coming your way soon! |
| **🚀 June 2025** | **Repository Structure Finalized!** 🎯<br/>We've established the perfect organizational structure for this repository. Everything is now in its right place for optimal collaboration and accessibility! |
| **🏆 March 2025** | **IJCAI 2025 Acceptance!** 🎊<br/>🎉 Our survey has been officially accepted by the prestigious **IJCAI 2025 Survey Track**! This is a major milestone for our research. |

*Stay tuned for more exciting developments! 🔔*

</div>

---

## 🎯 Overview

### 🔬 Computational Pathology Research Hub

> **Your comprehensive gateway to cutting-edge research in AI-powered computational pathology**

Welcome to our **systematic compilation** of research works in computational pathology! This repository brings together groundbreaking publications from **premier conferences** and **top-tier journals**, creating an invaluable centralized resource for the global research community.

### 🌟 Why This Repository?

**Perfect for:** Researchers 👨‍🔬 | Practitioners 👩‍⚕️ | Students 🎓 | Anyone exploring the fascinating intersection of **Artificial Intelligence** and **Computational Pathology**

### 📚 What You'll Discover

#### 🏆 **Featured Content**
- **🎊 Our IJCAI 2025 Survey Paper** - *Published in the IJCAI 2025 Survey Track*
- **⚡ Latest High-Impact Research** - *Curated from top-tier conferences and journals*
- **📊 Essential Datasets** - *Commonly utilized in computational pathology research*
- **🏆 Comprehensive Benchmarks** - *Industry-standard evaluation frameworks*

**🚀 Ready to dive into the future of computational pathology?** Explore our carefully curated collection and accelerate your research journey!

---

## 📑 Our Survey

> ### **A Survey of Pathology Foundation Model: Progress and Future Directions**
> *IJCAI 2025 Survey Track*

**Abstract:** Computational pathology, which involves analyzing whole slide images for automated cancer diagnosis, relies on multiple instance learning, where performance depends heavily on the feature extractor and aggregator. Recent Pathology Foundation Models (PFMs), pretrained on large-scale histopathology data, have significantly enhanced both the extractor and aggregator, but they lack a systematic analysis framework. In this survey, we present a hierarchical taxonomy organizing PFMs through a top-down philosophy applicable to foundation model analysis in any domain: model scope, model pretraining, and model design. Additionally, we systematically categorize PFM evaluation tasks into slide-level, patch-level, multimodal, and biological tasks, providing comprehensive benchmarking criteria. Our analysis identifies critical challenges in both PFM development (pathology-specific methodology, end-to-end pretraining, data-model scalability) and utilization (effective adaptation, model maintenance), paving the way for future directions in this promising field.

<div align="center">
  <img src="MIL.png" alt="Hierarchical taxonomy integrated within MIL framework for Pathology Foundation Models" width="800">
  <p><em><strong>Figure 1:</strong> Schematic representation of our hierarchical taxonomy integrated within the MIL framework for PFMs.</em></p>
</div>

---

### 📄 Survey Paper Citation
If you find our paper useful, please consider citing our paper in your work:

```
@inproceedings{ijcai2025p1193,
  title={A Survey of Pathology Foundation Model: Progress and Future Directions},
  author={Xiong, Conghao and Chen, Hao and Sung, Joseph J. Y.},
  booktitle={Proceedings of the Thirty-Fourth International Joint Conference on Artificial Intelligence, IJCAI-25},
  pages={10751--10760},
  year={2025},
  month={8},
  note={Survey Track},
  doi={10.24963/ijcai.2025/1193},
  url={https://doi.org/10.24963/ijcai.2025/1193}
}
```

[IJCAI](https://www.ijcai.org/proceedings/2025/1193) | [PDF](https://www.ijcai.org/proceedings/2025/1193.pdf) | [arXiv](https://arxiv.org/abs/2504.04045)

> **Update policy:** This website is a living companion to the IJCAI 2025 survey. The IJCAI paper is the fixed camera-ready record; the website and JSON tables are maintained as live resources with updated venues, links, metadata, and curated table refinements.

---

### Hierarchical Taxonomy for PFMs
The following table presents **comprehensive technical specifications** for Our Surveyed PFMs according to our hierarchical taxonomy dimensions: Model Scope, Model Pretraining, and Model Design. This hierarchical taxonomy encompasses:

- **🔧 Model Scope** → Extractor-centric, Aggregator-centric, Hybrid-centric approaches  
- **⚙️ Model Pretraining** → Input modalities, base methods, magnification/resolution specifications  
- **🏗️ Model Design** → Model architectures, parameter counts, scale categories (XS to G)  
- **📏 Scale Hierarchy** → From 2.78M (XS) to 1.9B (G) parameters following model-scale categorization

**Input Modalities:** H&E **(H)**, Patch **(P)**, Text **(T)**, WSIs with unspecified stains **(W)**, IHC **(I)**, Genomics **(G)**, DNA **(D)**, RNA **(R)**.<br>
**Scale Categories:** XS, S, B, L, H, g, G (Extra-Small to Giant) based on parameter count

> 🔍 **Essential for developers** to understand PFM architectures, computational requirements, and implementation specifications for deployment in clinical and research environments.

<!-- BEGIN GENERATED TABLE: pfm_taxonomy -->
<!-- Generated from data/pfm_taxonomy.json. Do not edit this table directly. -->
<table class="model-comparison-table">
    <thead>
        <tr>
            <th colspan="1" style="text-align: center; vertical-align: middle;"></th>
            <th colspan="2" style="text-align: center; vertical-align: middle;"><strong>Model Scope</strong></th>
            <th colspan="3" style="text-align: center;"><strong>Model Pretraining</strong></th>
            <th colspan="3" style="text-align: center;"><strong>Model Design</strong></th>
        </tr>
        <tr>
            <th>Model</th>
            <th>Extractor</th>
            <th>Aggregator</th>
            <th>Input</th>
            <th>Base Method</th>
            <th>Mag/Res</th>
            <th>Architecture</th>
            <th># Params.</th>
            <th>Scale</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td class="model-name">CTransPath</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>H</td>
            <td>MoCov3</td>
            <td>10/224</td>
            <td class="architecture">Swin-T/14</td>
            <td class="params">28.3M</td>
            <td><span class="scale-badge scale-s">S</span></td>
        </tr>
        <tr>
            <td class="model-name">REMEDIS</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>H</td>
            <td>SimCLR</td>
            <td>Multi/224</td>
            <td class="architecture">ResNet-50</td>
            <td class="params">25.6M</td>
            <td><span class="scale-badge scale-s">S</span></td>
        </tr>
        <tr>
            <td class="model-name">HIPT</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="check-mark">✅</span></td>
            <td>H</td>
            <td>DINO</td>
            <td>20/256,4096</td>
            <td class="architecture">ViT-S/16-XS/256</td>
            <td class="params">21.7/2.78M</td>
            <td><span class="scale-badge scale-s">S</span>/<span class="scale-badge scale-xs">XS</span></td>
        </tr>
        <tr>
            <td class="model-name">PLIP</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>P, T</td>
            <td>CLIP</td>
            <td>20/224</td>
            <td class="architecture">ViT-B/32</td>
            <td class="params">87M</td>
            <td><span class="scale-badge scale-b">B</span></td>
        </tr>
        <tr>
            <td class="model-name">CONCH</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>W, T</td>
            <td>iBOT/CoCa</td>
            <td>20/256</td>
            <td class="architecture">ViT-B/16</td>
            <td class="params">86.3M</td>
            <td><span class="scale-badge scale-b">B</span></td>
        </tr>
        <tr>
            <td class="model-name">Phikon</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>H</td>
            <td>iBOT</td>
            <td>20/224</td>
            <td class="architecture">ViT-S/B/L/16</td>
            <td class="params">21.7/85.8/307M</td>
            <td><span class="scale-badge scale-s">S</span>/<span class="scale-badge scale-b">B</span>/<span class="scale-badge scale-l">L</span></td>
        </tr>
        <tr>
            <td class="model-name">UNI</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>H</td>
            <td>DINOv2</td>
            <td>20/256,512</td>
            <td class="architecture">ViT-L/16</td>
            <td class="params">307M</td>
            <td><span class="scale-badge scale-l">L</span></td>
        </tr>
        <tr>
            <td class="model-name">Virchow</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>H</td>
            <td>DINOv2</td>
            <td>20/224</td>
            <td class="architecture">ViT-H/14</td>
            <td class="params">632M</td>
            <td><span class="scale-badge scale-h">H</span></td>
        </tr>
        <tr>
            <td class="model-name">SINAI</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>H</td>
            <td>DINO/MAE</td>
            <td>Unknown</td>
            <td class="architecture">ViT-S/L</td>
            <td class="params">21.7M/303.3M</td>
            <td><span class="scale-badge scale-s">S</span>/<span class="scale-badge scale-l">L</span></td>
        </tr>
        <tr>
            <td class="model-name">CHIEF</td>
            <td><span class="cross-mark">❌</span></td>
            <td><span class="check-mark">✅</span></td>
            <td>H, T</td>
            <td>Sup.+CLIP</td>
            <td>10/224</td>
            <td class="architecture">CHIEF</td>
            <td class="params">1.2M</td>
            <td><span class="scale-badge scale-xs">XS</span></td>
        </tr>
        <tr>
            <td class="model-name">Prov-GigaPath</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="check-mark">✅</span></td>
            <td>H, I</td>
            <td>DINOv2/MAE</td>
            <td>20/256</td>
            <td class="architecture">ViT-g/14/LongNet</td>
            <td class="params">1.13B/85.1M</td>
            <td><span class="scale-badge scale-g">g</span>/<span class="scale-badge scale-b">B</span></td>
        </tr>
        <tr>
            <td class="model-name">Pathoduet</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>H, I</td>
            <td>MoCov3</td>
            <td>40/256,20/1024</td>
            <td class="architecture">ViT-B/16</td>
            <td class="params">85.8M</td>
            <td><span class="scale-badge scale-b">B</span></td>
        </tr>
        <tr>
            <td class="model-name">RudolfV</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>W</td>
            <td>DINOv2</td>
            <td>20,40,80/256</td>
            <td class="architecture">ViT-L/14</td>
            <td class="params">304M</td>
            <td><span class="scale-badge scale-l">L</span></td>
        </tr>
        <tr>
            <td class="model-name">PLUTO</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>W</td>
            <td>DINOv2+MAE+Fourier</td>
            <td>20,40/224</td>
            <td class="architecture">FlexiViT-S/16</td>
            <td class="params">22M</td>
            <td><span class="scale-badge scale-s">S</span></td>
        </tr>
        <tr>
            <td class="model-name">PRISM</td>
            <td><span class="cross-mark">❌</span></td>
            <td><span class="check-mark">✅</span></td>
            <td>H, T</td>
            <td>CoCa</td>
            <td>20/224</td>
            <td class="architecture">Perceiver</td>
            <td class="params">45.0M</td>
            <td><span class="scale-badge scale-s">S</span></td>
        </tr>
        <tr>
            <td class="model-name">TANGLE</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="check-mark">✅</span></td>
            <td>H, G</td>
            <td>iBOT/SimCLR</td>
            <td>20/224</td>
            <td class="architecture">ViT-B/16/ABMIL</td>
            <td class="params">86.3/2.3M</td>
            <td><span class="scale-badge scale-b">B</span>/<span class="scale-badge scale-xs">XS</span></td>
        </tr>
        <tr>
            <td class="model-name">MUSK</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>H, T</td>
            <td>MIM</td>
            <td>10,20,40/384</td>
            <td class="architecture">BEiT-3</td>
            <td class="params">675M</td>
            <td><span class="scale-badge scale-h">H</span></td>
        </tr>
        <tr>
            <td class="model-name">BEPH</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>H</td>
            <td>MIM</td>
            <td>40/224</td>
            <td class="architecture">BEiTv2</td>
            <td class="params">192.55M</td>
            <td><span class="scale-badge scale-b">B</span></td>
        </tr>
        <tr>
            <td class="model-name">Hibou</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>W</td>
            <td>DINOv2</td>
            <td>Unknown</td>
            <td class="architecture">ViT-B/14, ViT-L/14</td>
            <td class="params">86.3/307M</td>
            <td><span class="scale-badge scale-b">B</span>/<span class="scale-badge scale-l">L</span></td>
        </tr>
        <tr>
            <td class="model-name">mSTAR+</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="check-mark">✅</span></td>
            <td>H, G, T</td>
            <td>CLIP/ST</td>
            <td>20/256</td>
            <td class="architecture">TransMIL+/ViT-L</td>
            <td class="params">2.67/307M</td>
            <td><span class="scale-badge scale-xs">XS</span>/<span class="scale-badge scale-l">L</span></td>
        </tr>
        <tr>
            <td class="model-name">GPFM</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>H</td>
            <td>UKD</td>
            <td>40/512</td>
            <td class="architecture">ViT-L/14</td>
            <td class="params">307M</td>
            <td><span class="scale-badge scale-l">L</span></td>
        </tr>
        <tr>
            <td class="model-name">Virchow2G</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>W</td>
            <td>DINOv2</td>
            <td>5,10,20,40/224</td>
            <td class="architecture">ViT-G/14</td>
            <td class="params">1.9B</td>
            <td><span class="scale-badge scale-g">G</span></td>
        </tr>
        <tr>
            <td class="model-name">MADELEINE</td>
            <td><span class="cross-mark">❌</span></td>
            <td><span class="check-mark">✅</span></td>
            <td>W</td>
            <td>CLIP</td>
            <td>10,20/256</td>
            <td class="architecture">MH-ABMIL</td>
            <td class="params">5.0M</td>
            <td><span class="scale-badge scale-xs">XS</span></td>
        </tr>
        <tr>
            <td class="model-name">Phikon-v2</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>W</td>
            <td>DINOv2</td>
            <td>20/224</td>
            <td class="architecture">ViT-L/16</td>
            <td class="params">307M</td>
            <td><span class="scale-badge scale-l">L</span></td>
        </tr>
        <tr>
            <td class="model-name">TITAN</td>
            <td><span class="cross-mark">❌</span></td>
            <td><span class="check-mark">✅</span></td>
            <td>W, T</td>
            <td>iBOT/CoCa</td>
            <td>20/8192</td>
            <td class="architecture">TITAN/TITAN-V</td>
            <td class="params">48.5/42.1M</td>
            <td><span class="scale-badge scale-s">S</span></td>
        </tr>
        <tr>
            <td class="model-name">KEEP</td>
            <td><span class="check-mark">✅</span></td>
            <td><span class="cross-mark">❌</span></td>
            <td>W, T</td>
            <td>KEVL/CLIP-style VLP</td>
            <td>20/224</td>
            <td class="architecture">UNI</td>
            <td class="params">307M</td>
            <td><span class="scale-badge scale-l">L</span></td>
        </tr>
        <tr>
            <td class="model-name">THREADS</td>
            <td><span class="cross-mark">❌</span></td>
            <td><span class="check-mark">✅</span></td>
            <td>H, D, R</td>
            <td>CLIP</td>
            <td>20/512</td>
            <td class="architecture">MH-ABMIL</td>
            <td class="params">11.3M</td>
            <td><span class="scale-badge scale-xs">XS</span></td>
        </tr>
    </tbody>
</table>
<!-- END GENERATED TABLE: pfm_taxonomy -->

### Foundation Models Overview
The following comprehensive table presents the surveyed PFMs with detailed technical specifications aligned with our hierarchical taxonomy. This systematic compilation encompasses models from premier venues spanning the latest advances in computational pathology:

- **🏆 Publication Venues** → Nature, Nature Medicine, CVPR, ECCV, and leading conferences  
- **🔬 Training Methods** → Self-supervised learning, contrastive learning, masked image modeling  
- **🏗️ Model Architectures** → Vision Transformers, ResNet, BEiT, Swin Transformers  
- **📊 Training Scale** → Up to 3.1M WSIs and 2B+ patches for pretraining  
- **🔗 Complete Resources** → GitHub repositories, HuggingFace models, research papers, docker images

**Technical Details:** Publication venue, pretraining methodology, model architecture, data sources, dataset statistics, and direct access links to implementations and pre-trained models.

> 🚀 **Essential reference** for researchers to explore PFM specifications, access implementations, and compare training scales across the computational pathology landscape.

<!-- BEGIN GENERATED TABLE: foundation_models -->
<!-- Generated from data/foundation_models.json. Do not edit this table directly. -->
<table class="model-comparison-table">
    <thead>
        <tr>
            <th>Venue</th>
            <th>Model</th>
            <th>Method</th>
            <th>Architecture</th>
            <th>Data Source</th>
            <th>Data Statistics</th>
            <th>Links</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td class="venue"><strong>MedIA</strong></td>
            <td class="model-name">CTransPath</td>
            <td>SRCL</td>
            <td class="architecture">Swin-T/14</td>
            <td>TCGA + PAIP</td>
            <td>32,220 WSIs<br>15,580,262 Patches</td>
            <td><a href="https://github.com/Xiyue-Wang/TransPath">GitHub</a> <a href="https://www.sciencedirect.com/science/article/pii/S1361841522002043">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nat. Biomed. Eng.</strong></td>
            <td class="model-name">REMEDIS</td>
            <td>SimCLR</td>
            <td class="architecture">ResNet-50</td>
            <td>TCGA</td>
            <td>29,018 WSIs<br>50 Million Patches</td>
            <td><a href="https://www.nature.com/articles/s41551-023-01049-7">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>CVPR</strong></td>
            <td class="model-name">HIPT</td>
            <td>DINO</td>
            <td class="architecture">ViT-S/16<br>ViT-XS/256</td>
            <td>TCGA</td>
            <td>10,678 H&amp;E WSIs<br>~ 104 Million Patches</td>
            <td><a href="https://github.com/mahmoodlab/HIPT">GitHub</a> <a href="https://openaccess.thecvf.com/content/CVPR2022/papers/Chen_Scaling_Vision_Transformers_to_Gigapixel_Images_via_Hierarchical_Self-Supervised_Learning_CVPR_2022_paper.pdf">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nat. Med.</strong></td>
            <td class="model-name">PLIP</td>
            <td>CLIP</td>
            <td class="architecture">ViT-B/32</td>
            <td>OpenPath</td>
            <td>208,414 Image-Text Pairs</td>
            <td><a href="https://huggingface.co/vinid/plip">HuggingFace</a> <a href="https://github.com/PathologyFoundation/plip">GitHub</a> <a href="https://www.nature.com/articles/s41591-023-02504-3">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nat. Med.</strong></td>
            <td class="model-name">CONCH</td>
            <td>P: iBOT<br>A: CoCa</td>
            <td class="architecture">P: ViT-B/16<br>A: GPT-style</td>
            <td>In-house</td>
            <td>21,442 WSIs<br>16 Million Patches<br>&gt; 1.17M Image-Text Pairs</td>
            <td><a href="https://huggingface.co/MahmoodLab/CONCH">HuggingFace</a> <a href="https://github.com/mahmoodlab/CONCH">GitHub</a> <a href="https://www.nature.com/articles/s41591-024-02856-4">PDF</a></td>
        </tr>
        <tr>
            <td class="venue">medRxiv</td>
            <td class="model-name">Phikon</td>
            <td>iBOT</td>
            <td class="architecture">ViT-S/B/L/16</td>
            <td>TCGA</td>
            <td>6,093 WSIs<br>43,374,634 Patches</td>
            <td><a href="https://huggingface.co/owkin/phikon">HuggingFace</a> <a href="https://github.com/owkin/HistoSSLscaling?tab=readme-ov-file">GitHub</a> <a href="https://www.medrxiv.org/content/10.1101/2023.07.21.23292757v2.full.pdf">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nat. Med.</strong></td>
            <td class="model-name">UNI</td>
            <td>DINOv2</td>
            <td class="architecture">ViT-L/16</td>
            <td>Mass-100K</td>
            <td>100,426 H&amp;E WSIs<br>100,130,900 Patches</td>
            <td><a href="https://huggingface.co/MahmoodLab/UNI">HuggingFace</a> <a href="https://github.com/mahmoodlab/UNI/">GitHub</a> <a href="https://www.nature.com/articles/s41591-024-02857-3">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nat. Med.</strong></td>
            <td class="model-name">Virchow</td>
            <td>DINOv2</td>
            <td class="architecture">ViT-H/14</td>
            <td>MSKCC</td>
            <td>1,488,550 H&amp;E WSIs<br>2 Billion Patches</td>
            <td><a href="https://huggingface.co/paige-ai/Virchow">HuggingFace</a> <a href="https://github.com/Paige-AI/paige-ml-sdk">GitHub</a> <a href="https://www.nature.com/articles/s41591-024-03141-0">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>AAAI S.</strong></td>
            <td class="model-name">SINAI</td>
            <td>DINO<br>MAE</td>
            <td class="architecture">ViT-S<br>ViT-L</td>
            <td>Mount Sinai<br>Health System</td>
            <td>423,563 H&amp;E WSIs<br>3.2 Billion Patches</td>
            <td><a href="https://github.com/fuchs-lab-public/OPAL/tree/main/SinaiPathologyFoundationModels">GitHub</a> <a href="https://arxiv.org/pdf/2310.07033">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nature</strong></td>
            <td class="model-name">CHIEF</td>
            <td>P: Pretrained<br>S: Sup.+CLIP</td>
            <td class="architecture">P: CTransPath<br>S: CHIEF</td>
            <td>Public +<br>In-house</td>
            <td>60,530 H&amp;E WSIs<br>~ 15 Million Patches</td>
            <td><a href="https://hub.docker.com/r/chiefcontainer/chief/">Docker</a> <a href="https://github.com/hms-dbmi/chief">GitHub</a> <a href="https://www.nature.com/articles/s41586-024-07894-z">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nature</strong></td>
            <td class="model-name">Prov-GigaPath</td>
            <td>P: DINOv2<br>S: MAE<br>A: CLIP</td>
            <td class="architecture">P: ViT-g/14<br>S: LongNet</td>
            <td>Providence<br>Health System</td>
            <td>171,189 WSIs<br>1,384,860,229 Patches</td>
            <td><a href="https://huggingface.co/prov-gigapath/prov-gigapath">HuggingFace</a> <a href="https://github.com/prov-gigapath/prov-gigapath">GitHub</a> <a href="https://www.nature.com/articles/s41586-024-07441-w">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>MedIA</strong></td>
            <td class="model-name">Pathoduet</td>
            <td>Enhanced<br>MoCov3</td>
            <td class="architecture">ViT-B/16</td>
            <td>TCGA</td>
            <td>11,000 WSIs<br>13,166,437 Patches</td>
            <td><a href="https://github.com/openmedlab/PathoDuet">GitHub</a> <a href="https://www.sciencedirect.com/science/article/pii/S1361841524002147">PDF</a></td>
        </tr>
        <tr>
            <td class="venue">arXiv</td>
            <td class="model-name">RudolfV</td>
            <td>DINOv2</td>
            <td class="architecture">ViT-L/14</td>
            <td>TCGA +<br>In-house</td>
            <td>133,998 WSIs<br>1.25 Billion Patches</td>
            <td><a href="https://arxiv.org/pdf/2401.04079">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>ICML W.</strong></td>
            <td class="model-name">PLUTO</td>
            <td>DINOv2+<br>MAE+Fourier</td>
            <td class="architecture">FlexiViT-S/16</td>
            <td>TCGA +<br>Proprietary</td>
            <td>158,852 WSIs<br>195 Million Patches</td>
            <td><a href="https://arxiv.org/pdf/2405.07905">PDF</a></td>
        </tr>
        <tr>
            <td class="venue">arXiv</td>
            <td class="model-name">PRISM</td>
            <td>P: Pretrained<br>S: CoCa</td>
            <td class="architecture">P: Virchow<br>S: Perceiver</td>
            <td>MSKCC</td>
            <td>587,196 WSIs<br>195K Pathology Reports</td>
            <td><a href="https://huggingface.co/paige-ai/Prism">HuggingFace</a> <a href="https://arxiv.org/pdf/2405.10254">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>CVPR</strong></td>
            <td class="model-name">TANGLE</td>
            <td>P: iBOT<br>S: Alignment</td>
            <td class="architecture">P: ViT-B/16<br>S: ABMIL</td>
            <td>TG-GATEs<br>TCGA-BRCA<br>TCGA-NSCLC</td>
            <td>Visual pretraining: 47,227 WSIs<br>15M Patches<br>S+E RNA pairs: 6,597 liver<br>1,020 breast<br>1,012 lung</td>
            <td><a href="https://github.com/mahmoodlab/TANGLE">GitHub</a> <a href="https://openaccess.thecvf.com/content/CVPR2024/papers/Jaume_Transcriptomics-guided_Slide_Representation_Learning_in_Computational_Pathology_CVPR_2024_paper.pdf">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nature</strong></td>
            <td class="model-name">MUSK</td>
            <td>UMP</td>
            <td class="architecture">BEiT-3</td>
            <td>Quilt-1M +<br>PathAsst</td>
            <td>~33,000 H&amp;E WSIs<br>50M Patches<br>1M Image-Text Pairs</td>
            <td><a href="https://huggingface.co/xiangjx/musk">HuggingFace</a> <a href="https://github.com/lilab-stanford/MUSK">GitHub</a> <a href="https://www.nature.com/articles/s41586-024-08378-w">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nat. Commun.</strong></td>
            <td class="model-name">BEPH</td>
            <td>MIM</td>
            <td class="architecture">BEiTv2</td>
            <td>TCGA</td>
            <td>11,760 WSIs<br>11,774,353 Patches</td>
            <td><a href="https://github.com/Zhcyoung/BEPH">GitHub</a> <a href="https://www.nature.com/articles/s41467-025-57587-y">PDF</a></td>
        </tr>
        <tr>
            <td class="venue">arXiv</td>
            <td class="model-name">Hibou</td>
            <td>DINOv2</td>
            <td class="architecture">ViT-L/14<br>ViT-B/14</td>
            <td>Proprietary</td>
            <td>936,441 H&amp;E WSIs<br>202,464 non-H&amp;E WSIs<br>ViT-L: 1.2B Patches<br>ViT-B: 512M Patches</td>
            <td><a href="https://huggingface.co/histai/hibou-L">HuggingFace</a> <a href="https://github.com/HistAI/hibou">GitHub</a> <a href="https://arxiv.org/pdf/2406.05074">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nat. Commun.</strong></td>
            <td class="model-name">mSTAR+</td>
            <td>S: CLIP<br>P: mSTAR</td>
            <td class="architecture">S: TransMIL+ (pretrained aggregator)<br>P: ViT-L</td>
            <td>TCGA</td>
            <td>11,727 WSIs<br>22,127 Pretraining Modality Pairs<br>26,169 Curated Modality Pairs</td>
            <td><a href="https://huggingface.co/Wangyh/mSTAR">HuggingFace</a> <a href="https://github.com/Innse/mSTAR">GitHub</a> <a href="https://www.nature.com/articles/s41467-025-66220-x">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nat. Biomed. Eng.</strong></td>
            <td class="model-name">GPFM</td>
            <td>UKD</td>
            <td class="architecture">ViT-L/14</td>
            <td>33 Public<br>Dataset</td>
            <td>72,280 WSIs<br>190,212,668 Patches</td>
            <td><a href="https://huggingface.co/majiabo/GPFM">HuggingFace</a> <a href="https://github.com/birkhoffkiki/GPFM">GitHub</a> <a href="https://www.nature.com/articles/s41551-025-01488-4">PDF</a></td>
        </tr>
        <tr>
            <td class="venue">arXiv</td>
            <td class="model-name">Virchow2
Virchow2G</td>
            <td>Enhanced<br>DINOv2</td>
            <td class="architecture">ViT-H/14<br>ViT-G/14</td>
            <td>MSKCC +<br>Worldwide</td>
            <td>3,134,922 WSIs<br>with Diverse Stains</td>
            <td><a href="https://huggingface.co/paige-ai/Virchow2">HuggingFace</a> <a href="https://arxiv.org/pdf/2408.00738">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>ECCV</strong></td>
            <td class="model-name">MADELEINE</td>
            <td>P: Pretrained<br>S: CLIP + GOT</td>
            <td class="architecture">P: CONCH<br>S:MH-ABMIL</td>
            <td>Acrobat +<br>BWH</td>
            <td>16,281 WSIs<br>with Diverse Stains</td>
            <td><a href="https://huggingface.co/MahmoodLab/madeleine">HuggingFace</a> <a href="https://github.com/mahmoodlab/MADELEINE">GitHub</a> <a href="https://link.springer.com/chapter/10.1007/978-3-031-73414-4_2">PDF</a></td>
        </tr>
        <tr>
            <td class="venue">arXiv</td>
            <td class="model-name">Phikon-v2</td>
            <td>DINOv2</td>
            <td class="architecture">ViT-L/16</td>
            <td>Public +<br>In-house</td>
            <td>58,359 WSIs<br>456,060,584 Patches</td>
            <td><a href="https://huggingface.co/owkin/phikon-v2">HuggingFace</a> <a href="https://arxiv.org/pdf/2409.09173">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Nat. Med.</strong></td>
            <td class="model-name">TITAN</td>
            <td>P: Pretrained<br>Stage1: iBOT<br>Stage2: CoCa</td>
            <td class="architecture">P: CONCHv1.5<br>S: ViT-T/14</td>
            <td>Mass-340K</td>
            <td>335,645 WSIs<br>423,122 Image-Text Pairs<br>182,862 WSI-Text Pairs</td>
            <td><a href="https://huggingface.co/MahmoodLab/TITAN">HuggingFace</a> <a href="https://github.com/mahmoodlab/TITAN">GitHub</a> <a href="https://www.nature.com/articles/s41591-025-03982-3">PDF</a></td>
        </tr>
        <tr>
            <td class="venue"><strong>Cancer Cell</strong></td>
            <td class="model-name">KEEP</td>
            <td>KEVL</td>
            <td class="architecture">UNI</td>
            <td>Quilt-1M +<br>OpenPath</td>
            <td>143K KG-structured Image-Text Semantic Groups<br>Hierarchical Medical KG</td>
            <td><a href="https://huggingface.co/Astaxanthin/KEEP">HuggingFace</a> <a href="https://github.com/MAGIC-AI4Med/KEEP">GitHub</a> <a href="https://doi.org/10.1016/j.ccell.2026.01.019">DOI</a></td>
        </tr>
        <tr>
            <td class="venue">arXiv</td>
            <td class="model-name">THREADS</td>
            <td>P: Pretrained<br>S: CLIP</td>
            <td class="architecture">P: CONCHv1.5<br>S: MH-ABMIL</td>
            <td>MBTG-47K:<br>MGH+BWH<br>+TCGA<br>+GTEx</td>
            <td>47,171 H&amp;E WSIs<br>125,148,770 Patches<br>26,615 Bulk RNA<br>20,556 DNA Variants</td>
            <td><a href="https://huggingface.co/datasets/MahmoodLab/Patho-Bench">Benchmark/Data</a> <a href="https://github.com/mahmoodlab/patho-bench">Benchmark Code</a> <a href="https://arxiv.org/pdf/2501.16652">Paper</a></td>
        </tr>
    </tbody>
</table>
<!-- END GENERATED TABLE: foundation_models -->

### Evaluation Benchmark
The following comparison table systematically evaluates the PFMs across **13 distinct evaluation tasks** within our comprehensive evaluation benchmark. The analysis spans four critical capability domains aligned with the Multiple Instance Learning (MIL) paradigm:

- **🩻 Slide-Level Tasks** → WSI classification, survival prediction, retrieval, segmentation  
- **🧩 Patch-Level Tasks** → Patch classification, patch-to-patch analysis, segmentation  
- **🤖 Multimodal Tasks** → Image-to-text, text-to-image, report generation, VQA  
- **🧬 Biological Tasks** → Genetic alteration, molecular prediction  

**Evaluation Paradigms:** Zero-shot **(Z)**, Few-shot **(F)**, Complete Training **(C)**, Not Available **(❌)**

> 💡 **Critical for practitioners** seeking to identify optimal PFMs for specific tasks, from basic WSI classification to advanced multimodal AI tasks.

<!-- BEGIN GENERATED TABLE: evaluation_benchmark -->
<!-- Generated from data/evaluation_benchmark.json. Do not edit this table directly. -->
<table style="border-collapse: collapse; width: 100%;">
  <thead>
    <tr>
      <th rowspan="2" style="text-align: center; vertical-align: middle;"><strong>Model</strong></th>
      <th colspan="4" style="text-align: center;"><strong>Slide Level</strong></th>
      <th colspan="3" style="text-align: center;"><strong>Patch Level</strong></th>
      <th colspan="4" style="text-align: center;"><strong>Multimodal</strong></th>
      <th colspan="2" style="text-align: center;"><strong>Biological</strong></th>
    </tr>
    <tr>
      <th style="text-align: center;"><strong>Cls.</strong></th>
      <th style="text-align: center;"><strong>Surv.</strong></th>
      <th style="text-align: center;"><strong>Retri.</strong></th>
      <th style="text-align: center;"><strong>Seg.</strong></th>
      <th style="text-align: center;"><strong>Cls.</strong></th>
      <th style="text-align: center;"><strong>P2P</strong></th>
      <th style="text-align: center;"><strong>Seg.</strong></th>
      <th style="text-align: center;"><strong>I2T</strong></th>
      <th style="text-align: center;"><strong>T2I</strong></th>
      <th style="text-align: center;"><strong>RG</strong></th>
      <th style="text-align: center;"><strong>VQA</strong></th>
      <th style="text-align: center;"><strong>GA</strong></th>
      <th style="text-align: center;"><strong>MP</strong></th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f0f0f0;">
      <td>CTransPath</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">F/C</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr>
      <td>REMEDIS</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>HIPT</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr>
      <td>PLIP</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>CONCH</td>
      <td style="text-align: center;">Z/F/C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">Z/F</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr>
      <td>Phikon</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>UNI</td>
      <td style="text-align: center;">F/C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">F</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">F/C</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr>
      <td>Virchow</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>SINAI</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
    </tr>
    <tr>
      <td>CHIEF</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>Prov-GigaPath</td>
      <td style="text-align: center;">Z/C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">Z/C</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr>
      <td>Pathoduet</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">F/C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">F/C</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>RudolfV</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
    </tr>
    <tr>
      <td>PLUTO</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>PRISM</td>
      <td style="text-align: center;">Z/C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">F/C</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr>
      <td>TANGLE</td>
      <td style="text-align: center;">F</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>MUSK</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">Z/F/C</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
    </tr>
    <tr>
      <td>BEPH</td>
      <td style="text-align: center;">Z/F/C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>Hibou</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr>
      <td>mSTAR+</td>
      <td style="text-align: center;">Z/F/C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>GPFM</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr>
      <td>Virchow2</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>MADELEINE</td>
      <td style="text-align: center;">F</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">F/C</td>
    </tr>
    <tr>
      <td>Phikon-v2</td>
      <td style="text-align: center;">F/C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">F/C</td>
      <td style="text-align: center;">F/C</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>TITAN</td>
      <td style="text-align: center;">Z/F/C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">C</td>
    </tr>
    <tr>
      <td>KEEP</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
    </tr>
    <tr style="background-color: #f0f0f0;">
      <td>THREADS</td>
      <td style="text-align: center;">F/C</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">Z</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">❌</td>
      <td style="text-align: center;">C</td>
      <td style="text-align: center;">F/C</td>
    </tr>
  </tbody>
</table>
<!-- END GENERATED TABLE: evaluation_benchmark -->

## 📚 Curated Papers

**Paper tags:** `task` describes the final problem/output; `topic` describes the main technical route.

**Task tags:** `classification` WSI/patch/tile classification; `survival` prognosis/risk prediction; `segmentation` segmentation or localization; `generation` synthesis or augmentation; `molecular` gene/RNA/DNA/spatial transcriptomics/pathway prediction or generation; `language` VQA/caption/report/dialogue outputs; `compression` WSI compression; `benchmark` dataset or benchmark contribution.

**Topic tags:** `mil` MIL or slide-level aggregation; `foundation_model` pathology foundation model pretraining/adaptation/evaluation; `vision_language` image-text/report/language-prompt/VLM/LLM reasoning; `generative_model` diffusion, flow, VAE, or related generative modeling; `multi_omics` histology with gene/RNA/DNA/genomic/spatial transcriptomic/pathway data, not report text alone; `efficient_wsi` sampling, compression, scalable training/inference, or other WSI efficiency methods.

<details>
<summary><strong>Show curated paper list</strong></summary>

<!-- BEGIN GENERATED SECTION: curated_papers -->
<!-- Generated from data/curated_papers.json. Do not edit this section directly. -->
### ICML 2026

### CVPR 2026

### ICLR 2026
1. [ASMIL: Attention-Stabilized Multiple Instance Learning for Whole-Slide Imaging](https://iclr.cc/virtual/2026/poster/10010847): This paper proposes ASMIL, an attention-stabilized MIL framework that uses an anchor model, normalized sigmoid attention, and token random dropping, addressing unstable attention dynamics, over-concentrated attention, and overfitting in WSI diagnosis.<br>
   Tags: task: `classification`; topic: `mil`
2. [Exploiting Low-Dimensional Manifold of Features for Few-Shot Whole Slide Image Classification](https://iclr.cc/virtual/2026/poster/10010420): This paper proposes the Manifold Residual block, a plug-and-play module that preserves pathology foundation model feature geometry with a fixed random anchor and low-rank residual pathway, addressing overfitting and manifold distortion in few-shot WSI classification.<br>
   Tags: task: `classification`; topic: `foundation_model`, `mil`
3. [Multihead Mixture of Experts for Classification of Gigapixel Pathology Images](https://iclr.cc/virtual/2026/poster/10009435): This paper proposes MAMMOTH, a parameter-efficient multi-head mixture-of-experts transformation module for MIL pipelines, addressing the overlooked bottleneck between general-purpose patch features and task-specific slide-level aggregation.<br>
   Tags: task: `classification`; topic: `mil`
4. [Histopathology-Genomics Multi-modal Structural Representation Learning for Data-Efficient Precision Oncology](https://iclr.cc/virtual/2026/poster/10011779): This paper proposes MSRL, a graph-structure-learning framework for histopathology-genomics representation learning that models inter-case relevance and uses authentic genomics from related training cases, addressing missing genomics and data-efficient precision oncology prediction.<br>
   Tags: task: `survival`, `classification`, `molecular`; topic: `multi_omics`
5. [Fusing Pixels and Genes: Spatially-Aware Learning in Computational Pathology](https://iclr.cc/virtual/2026/poster/10006892): This paper proposes STAMP, a spatial-transcriptomics-augmented pathology representation learning framework that aligns pathology images with spatial gene expression using hierarchical multi-scale contrastive alignment, addressing weak molecular supervision in pathology image representations.<br>
   Tags: task: `molecular`; topic: `multi_omics`
6. [HistoPrism: Unlocking Functional Pathway Analysis from Pan-Cancer Histology via Gene Expression Prediction](https://iclr.cc/virtual/2026/poster/10011361): This paper proposes HistoPrism, an efficient transformer-based pan-cancer model for predicting spatial gene expression from H&E histology and a pathway-level benchmark, addressing cross-cancer generalization and functional coherence in histology-to-transcriptomics modeling.<br>
   Tags: task: `molecular`; topic: `multi_omics`
7. [Structural Prognostic Event Modeling for Multimodal Cancer Survival Analysis](https://iclr.cc/virtual/2026/poster/10009019): This paper proposes SlotSPE, a slot-based multimodal survival framework that compresses histology images and gene profiles into modality-specific prognostic event slots, addressing sparse patient-specific survival signals and interpretable multimodal interaction modeling.<br>
   Tags: task: `survival`; topic: `multi_omics`
8. [Bridging Radiology and Pathology Foundation Models via Concept-Based Multimodal Co-Adaptation](https://iclr.cc/virtual/2026/poster/10007362): This paper proposes Concept Tuning and Fusing, a parameter-efficient framework that uses clinically grounded concepts and shared prompt tokens to co-adapt radiology and pathology foundation models, addressing cross-domain multimodal fusion and interpretability.<br>
   Tags: task: `classification`, `survival`; topic: `foundation_model`, `vision_language`
9. [PathChat-SegR1: Reasoning Segmentation in Pathology via SO-GRPO](https://iclr.cc/virtual/2026/poster/10010784): This paper proposes PathChat-SegR1, a pathology reasoning-segmentation model with stain-invariant self-distillation and segmentation-optimized GRPO, addressing zero-shot pathology segmentation and the lack of pathology-specific reasoning segmentation benchmarks.<br>
   Tags: task: `segmentation`, `language`, `benchmark`; topic: `vision_language`

### AAAI 2026
1. [PathFLIP: Fine-grained Language-Image Pretraining for Versatile Computational Pathology](https://ojs.aaai.org/index.php/AAAI/article/view/37649): This paper proposes PathFLIP, a fine-grained pathology language-image pretraining framework that decomposes slide captions into region-level sub-captions and grounds them to WSI regions, addressing weak visual-text alignment for slide classification, retrieval, lesion localization, and instruction-following pathology analysis.<br>
   Tags: task: `classification`, `segmentation`, `language`; topic: `foundation_model`, `vision_language`
2. [Graph-Semantic Guided Learning for Virtual Immunohistochemistry Staining on Consecutive Histology Sections](https://ojs.aaai.org/index.php/AAAI/article/view/37807): This paper proposes GSGStain, a graph-semantic guided virtual IHC staining framework that builds cell graphs from H&E images and rectifies noisy biomarker semantics from adjacent IHC sections, addressing semantic underuse and section-misalignment artifacts in H&E-to-IHC generation.<br>
   Tags: task: `generation`; topic: `generative_model`
3. [Auxiliary Gene Learning: Spatial Gene Expression Estimation by Auxiliary Gene Selection](https://ojs.aaai.org/index.php/AAAI/article/view/37857): This paper proposes Auxiliary Gene Learning, which reformulates ignored low-expression genes as auxiliary prediction tasks and selects useful auxiliary genes with differentiable top-k bi-level optimization, addressing noisy and restricted target-gene supervision in spatial gene expression estimation from pathological images.<br>
   Tags: task: `molecular`; topic: `multi_omics`
4. [Towards Effective and Efficient Context-aware Nucleus Detection in Histopathology Whole Slide Images](https://ojs.aaai.org/index.php/AAAI/article/view/37860): This paper proposes an efficient context-aware nucleus detection method that reuses historical sliding-window features and nearby unlabeled patches instead of repeatedly cropping large field-of-view regions, addressing missing tissue context and high WSI inference latency.<br>
   Tags: task: `segmentation`; topic: `efficient_wsi`
5. [FedSDA: Federated Stain Distribution Alignment for Non-IID Histopathological Image Classification](https://ojs.aaai.org/index.php/AAAI/article/view/37918): This paper proposes FedSDA, a federated stain distribution alignment method that uses stain separation and privacy-conscious diffusion-based distribution modeling to align client stain distributions, addressing non-IID histopathology classification under decentralized data constraints.<br>
   Tags: task: `classification`; topic: `generative_model`
6. [HiFusion: Hierarchical Intra-Spot Alignment and Regional Context Fusion for Spatial Gene Expression Prediction from Histopathology](https://ojs.aaai.org/index.php/AAAI/article/view/38036): This paper proposes HiFusion, a spatial gene expression prediction framework that combines multi-resolution intra-spot morphology modeling with context-aware cross-scale fusion, addressing within-spot heterogeneity and noisy surrounding-tissue context in ST inference from H&E WSIs.<br>
   Tags: task: `molecular`; topic: `multi_omics`
7. [CiNuSeg: Class Incremental Nuclei Segmentation via Anchor-driven Consistency Learning with Dual Region Regularization](https://ojs.aaai.org/index.php/AAAI/article/view/38055): This paper proposes CiNuSeg, an anchor-driven consistency learning framework with dual region regularization for class-incremental nuclei segmentation, addressing new-cell-class adaptation while preserving prior nuclei segmentation knowledge.<br>
   Tags: task: `segmentation`
8. [MUSE: Multi-Scale Dense Self-Distillation for Nucleus Detection and Classification](https://ojs.aaai.org/index.php/AAAI/article/view/38170): This paper proposes MUSE, a multi-scale dense self-distillation method for nucleus detection and classification that uses coordinate-guided local self-distillation and large-field semi-supervised fine-tuning, addressing annotation scarcity and cross-scale representation learning in histopathological nuclei analysis.<br>
   Tags: task: `segmentation`, `classification`
9. [Dual-Path Knowledge-Augmented Contrastive Alignment Network for Spatially Resolved Transcriptomics](https://ojs.aaai.org/index.php/AAAI/article/view/38278): This paper proposes DKAN, a dual-path knowledge-augmented contrastive alignment network that uses gene semantic representations from external databases and one-stage contrastive learning, addressing weak biological context use and heterogeneous image-gene alignment in spatial transcriptomics prediction.<br>
   Tags: task: `molecular`; topic: `multi_omics`
10. [Content-aware Information Compression and Selection for Whole Slide Image Analysis](https://ojs.aaai.org/index.php/AAAI/article/view/38350): This paper proposes CICS, a plug-and-play WSI MIL module with context-aware compression and global-proximity selective attention, addressing redundant instance computation and uninformative feature interference in WSI classification and survival prediction.<br>
   Tags: task: `classification`, `survival`; topic: `mil`, `efficient_wsi`
11. [Libra-MIL: Multimodal Prototypes Stereoscopic Infused with Task-specific Language Priors for Few-shot Whole Slide Image Classification](https://ojs.aaai.org/index.php/AAAI/article/view/38415): This paper proposes Libra-MIL, a multimodal prototype-based MIL framework that uses frozen LLM-generated task-specific pathology entity descriptions, vision prototypes, and stereoscopic optimal transport fusion, addressing few-shot WSI classification and interpretability under bag-level supervision.<br>
   Tags: task: `classification`; topic: `mil`, `vision_language`
12. [Cancer Survival Prediction by Cyclic Generation and Multi-grained Alignment](https://ojs.aaai.org/index.php/AAAI/article/view/39060): This paper proposes CIMA, an end-to-end multimodal survival framework that cyclically imputes missing histopathology and genomics modalities and aligns slide patches with biological pathways, addressing incomplete genomics data and hard-to-interpret cross-modal interactions.<br>
   Tags: task: `survival`; topic: `multi_omics`, `generative_model`
13. [Palimpsest: Reconciling the CISS Trilemma for Incremental Nuclei Segmentation](https://ojs.aaai.org/index.php/AAAI/article/view/39458): This paper proposes Palimpsest, an exemplar-free incremental nuclei segmentation framework with parameter-conserving synthesis, similarity-aware centroid recalibration, and adaptive residual shading, addressing the stability-plasticity-scalability trade-off in evolving computational pathology segmentation.<br>
   Tags: task: `segmentation`
14. [Patho-R1: A Multimodal Reinforcement Learning-Based Pathology Expert Reasoner](https://ojs.aaai.org/index.php/AAAI/article/view/40071): This paper proposes Patho-R1, a pathology VLM reasoner trained through continued image-text pretraining, supervised chain-of-thought fine-tuning, and reinforcement learning, addressing diagnostic accuracy and reasoning plausibility in pathology classification, retrieval, VQA, and multiple-choice reasoning.<br>
   Tags: task: `classification`, `language`; topic: `foundation_model`, `vision_language`
15. [Patho-AgenticRAG: Towards Multimodal Agentic Retrieval-Augmented Generation for Pathology VLMs via Reinforcement Learning](https://ojs.aaai.org/index.php/AAAI/article/view/40239): This paper proposes Patho-AgenticRAG, a multimodal agentic RAG framework that retrieves page-level text-image evidence from pathology textbooks and supports planning and multi-turn search, addressing hallucination and weak visual evidence grounding in pathology VLM reasoning.<br>
   Tags: task: `language`; topic: `vision_language`

### NeurIPS 2025
1. [PathVQ: Reforming Computational Pathology Foundation Model for Whole Slide Image Analysis via Vector Quantization](https://proceedings.neurips.cc/paper_files/paper/2025/hash/59f278de1619bdb6b53fd04e8e0976e0-Abstract-Conference.html): This paper proposes PathVQ, a WSI foundation model framework that vector-quantizes spatial patch tokens into compact discrete codes and uses multi-scale VQ supervision for slide-level self-supervised learning, addressing the efficiency-representation trade-off in scalable pathology foundation models.<br>
   Tags: task: `classification`; topic: `foundation_model`, `efficient_wsi`
2. [CPathAgent: An Agent-based Foundation Model for Interpretable High-Resolution Pathology Image Analysis Mimicking Pathologists' Diagnostic Logic](https://proceedings.neurips.cc/paper_files/paper/2025/hash/933b5d002cf251b3e854d586e55ac58c-Abstract-Conference.html): This paper proposes CPathAgent, an agent-based pathology foundation model that navigates WSIs through zoom and move operations and unifies patch-, region-, and slide-level capabilities, addressing black-box WSI diagnosis by producing interpretable diagnostic summaries.<br>
   Tags: task: `language`, `benchmark`; topic: `foundation_model`, `vision_language`, `efficient_wsi`
3. [Single GPU Task Adaptation of Pathology Foundation Models for Whole Slide Image Analysis](https://proceedings.neurips.cc/paper_files/paper/2025/hash/10a3b1c30b8cceb507b9e8ddcc9a1a6a-Abstract-Conference.html): This paper proposes TAPFM, a single-GPU adaptation method that uses ViT attention for MIL aggregation while separately optimizing PFM representations and attention weights, making weakly supervised pathology foundation model adaptation practical for WSI mutation prediction.<br>
   Tags: task: `classification`, `molecular`; topic: `foundation_model`, `mil`, `efficient_wsi`
4. [Revisiting End-to-End Learning with Slide-level Supervision in Computational Pathology](https://proceedings.neurips.cc/paper_files/paper/2025/hash/eae33167166b44df7c929f70984c0c0b-Abstract-Conference.html): This paper proposes ABMILX with global correlation-based attention refinement and efficient multi-scale random patch sampling, revisiting end-to-end slide-level training to address the disjoint optimization and high compute cost of two-stage WSI MIL pipelines.<br>
   Tags: task: `classification`, `survival`; topic: `mil`, `efficient_wsi`
5. [Navigating the MIL Trade-Off: Flexible Pooling for Whole Slide Image Classification](https://openreview.net/forum?id=RIL1vOuZOC): This paper proposes Maxsoft, a flexible MIL pooling function derived from temperature-controlled log-sum-exp pooling, together with PerPatch augmentation, to balance mean-like robustness and max-like sensitivity for low-data WSI classification.<br>
   Tags: task: `classification`; topic: `mil`
6. [Sequential Attention-based Sampling for Histopathological Analysis](https://nips.cc/virtual/2025/poster/115302): This paper proposes SASHA, a deep reinforcement learning framework that combines hierarchical attention-based MIL feature learning with sequential patch sampling, addressing WSI inference cost by selectively zooming into only 10-20% of high-resolution patches.<br>
   Tags: task: `classification`; topic: `mil`, `efficient_wsi`
7. [MAPLE: Multi-scale Attribute-enhanced Prompt Learning for Few-shot Whole Slide Image Classification](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a94a8800a4b0af45600bab91164849df-Abstract-Conference.html): This paper proposes MAPLE, a few-shot WSI classification framework that uses LLM-generated entity- and slide-level prompts, entity-guided cross-attention, and cross-scale entity graph learning to capture subtype-specific histological attributes under limited labels.<br>
   Tags: task: `classification`; topic: `foundation_model`, `vision_language`, `mil`
8. [Cancer Survival Analysis via Zero-shot Tumor Microenvironment Segmentation on Low-resolution Whole Slide Pathology Images](https://proceedings.neurips.cc/paper_files/paper/2025/hash/527d9d8f89aec80d634e366a97f49ba8-Abstract-Conference.html): This paper proposes ZTSurv, an end-to-end survival framework that performs zero-shot tumor and stroma segmentation from TIL maps on 50x downsampled WSIs and builds heterogeneous graphs over TME components, reducing annotation and computational costs for prognosis prediction.<br>
   Tags: task: `survival`, `segmentation`; topic: `efficient_wsi`
9. [Learning Relative Gene Expression Trends from Pathology Images in Spatial Transcriptomics](https://proceedings.neurips.cc/paper_files/paper/2025/hash/7d535a224c8ae54ba75bac0457b6b279-Abstract-Conference.html): This paper proposes STRank, a relative-expression learning objective that predicts gene-expression trends rather than absolute values from pathology images, addressing stochastic noise and batch effects in spatial transcriptomics prediction.<br>
   Tags: task: `molecular`; topic: `multi_omics`
10. [GeneFlow: Translation of Single-cell Gene Expression to Histopathological Images via Rectified Flow](https://proceedings.neurips.cc/paper_files/paper/2025/hash/40ae6c3a8dea3b20ea2352b33f52243f-Abstract-Conference.html): This paper proposes GeneFlow, a rectified-flow framework with an attention-based RNA encoder and conditional UNet to translate single- and multi-cell gene expression into paired histopathology images, addressing the many-to-one mapping between transcriptomics and morphology.<br>
   Tags: task: `generation`, `molecular`; topic: `multi_omics`, `generative_model`
11. [D-VST: Diffusion Transformer for Pathology-Correct Tone-Controllable Cross-Dye Virtual Staining of Whole Slide Images](https://proceedings.neurips.cc/paper_files/paper/2025/hash/048445f5e3321dc9721930b15ba9387b-Abstract-Conference.html): This paper proposes D-VST, a diffusion virtual staining transformer with separate pathology and tone encoders plus frequency-aware adaptive patch sampling, addressing pathology leakage and efficient billion-pixel WSI cross-dye virtual staining.<br>
   Tags: task: `generation`; topic: `generative_model`, `efficient_wsi`
12. [SGCD: Stain-Guided CycleDiffusion for Unsupervised Domain Adaptation of Histopathology Image Classification](https://proceedings.neurips.cc/paper_files/paper/2025/hash/37964391303da7d70d07e83d2b0c3c5e-Abstract-Conference.html): This paper proposes SGCD, a stain-guided dual diffusion framework with bidirectional generative constraints and consistency loss, addressing unpaired domain translation while preserving discriminative features for histopathology classification.<br>
   Tags: task: `classification`, `generation`; topic: `generative_model`
13. [Semantic and Visual Crop-Guided Diffusion Models for Heterogeneous Tissue Synthesis in Histopathology](https://openreview.net/forum?id=yNVDkAjGjw): This paper proposes a latent diffusion model conditioned on semantic segmentation maps and tissue-specific visual crops, with a self-supervised extension for unannotated TCGA WSIs, addressing heterogeneous histopathology synthesis and annotated data scarcity.<br>
   Tags: task: `generation`, `segmentation`; topic: `generative_model`
14. [MATCH: Multi-faceted Adaptive Topo-Consistency for Semi-Supervised Histopathology Segmentation](https://proceedings.neurips.cc/paper_files/paper/2025/hash/97e2df4bb8b2f1913657344a693166a2-Abstract-Conference.html): This paper proposes MATCH, a semi-supervised histopathology segmentation framework that enforces topological consistency across dropout- and snapshot-perturbed predictions and matches structures using spatial overlap and global alignment, addressing limited labels and noisy dense tissue objects.<br>
   Tags: task: `segmentation`
15. [THUNDER: Tile-level Histopathology image UNDERstanding benchmark](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e3a2bd22ef74970b2fff74a16f806237-Abstract-Datasets_and_Benchmarks_Track.html): This paper introduces THUNDER, a tile-level benchmark for digital pathology foundation models that compares 23 models across 16 datasets while analyzing downstream performance, feature spaces, robustness, and uncertainty, addressing fragmented evaluation of pathology feature extractors.<br>
   Tags: task: `benchmark`; topic: `foundation_model`
16. [STARC-9: A Large-scale Dataset for Multi-Class Tissue Classification for CRC Histopathology](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f90cd97544e17dfd76af5c4f1b698a50-Abstract-Datasets_and_Benchmarks_Track.html): This paper introduces STARC-9, a 630K-tile CRC histopathology dataset across nine tissue classes, curated with DeepCluster++ and pathologist verification, addressing diversity, class balance, and quality limitations in public CRC tissue classification datasets.<br>
   Tags: task: `classification`, `segmentation`, `benchmark`; topic: `foundation_model`

### ICCV 2025
1. [Graph Domain Adaptation with Dual-branch Encoder and Two-level Alignment for Whole Slide Image-based Survival Prediction](https://arxiv.org/abs/2411.14001): This paper proposes a dual-branch graph encoder with message-passing and shortest-path branches, together with two-level alignment at the category and feature levels to capture semantic information from WSIs and mitigate domain shifts between datasets.<br>
   Tags: task: `survival`; topic: `mil`
2. [Continual Multiple Instance Learning with Enhanced Localization for Histopathological Whole Slide Image Analysis](https://arxiv.org/abs/2507.02395): This paper proposes CoMEL, a continual MIL framework that combines Grouped Double Attention Transformer instance encoding, bag-prototype pseudo-labeling, and orthogonal weighted LoRA to address forgetting and instance localization in weakly supervised WSI analysis.<br>
   Tags: task: `classification`, `segmentation`; topic: `mil`
3. [Cracking Instance Jigsaw Puzzles: An Alternative to Multiple Instance Learning for Whole Slide Image Analysis](https://arxiv.org/abs/2507.08178): This paper proposes an instance jigsaw-puzzle alternative to permutation-invariant MIL, using a Siamese network grounded in optimal transport to restore shuffled instance order and capture spatial and semantic correlations for WSI classification and survival prediction.<br>
   Tags: task: `classification`, `survival`; topic: `mil`
4. [Flow-MIL: Constructing Highly-expressive Latent Feature Space For Whole Slide Image Classification Using Normalizing Flow](https://iccv.thecvf.com/virtual/2025/poster/2490): This paper proposes Flow-MIL, which maps instance features into a simple, highly expressive latent space that preserves critical semantics via a normalizing-flow latent semantic embedding space and GMM-based latent prototypes, enabling better instance-level insight and stronger slide-level predictions.<br>
   Tags: task: `classification`; topic: `mil`, `generative_model`
5. [GMMamba: Group Masking Mamba for Whole Slide Image Classification](https://iccv.thecvf.com/virtual/2025/poster/1554): This paper proposes GMMamba, which couples intra-group masking Mamba and cross-group super-feature sampling to form compact local representations and discriminative global features, thereby reducing redundant or uninformative instances and better modeling long-range dependencies in WSIs.<br>
   Tags: task: `classification`; topic: `mil`, `efficient_wsi`
6. [Bridging Local Inductive Bias and Long-Range Dependencies with Pixel-Mamba for End-to-end Whole Slide Image Analysis](https://arxiv.org/abs/2412.16711): This paper introduces Pixel-Mamba, which incorporates local inductive biases through progressively expanding tokens to hierarchically combine both local and global information and address computational and representational challenges.<br>
   Tags: task: `classification`, `survival`; topic: `efficient_wsi`
7. [WSI-LLaVA: A Multimodal Large Language Model for Whole Slide Image](https://arxiv.org/abs/2412.02141): This paper proposes WSI-LLaVA, a WSI-level MLLM trained through WSI-text alignment, feature-space alignment, and task-specific instruction tuning, and introduces WSI-Bench to address patch-level MLLMs limited whole-slide morphological reasoning.<br>
   Tags: task: `language`, `benchmark`; topic: `foundation_model`, `vision_language`
8. [PS3: A Multimodal Transformer Integrating Pathology Reports with Histology Images and Biological Pathways for Cancer Survival Prediction](https://arxiv.org/abs/2509.20022): This paper proposes PS3, a prototype-based multimodal transformer that integrates pathology reports, histology whole slide images, and pathway-level transcriptomics, enabling effective intra-modal and cross-modal attention for survival prediction and addressing modality imbalance in early fusion.<br>
   Tags: task: `survival`; topic: `vision_language`, `multi_omics`
9. [Controllable Latent Space Augmentation for Digital Pathology](https://arxiv.org/abs/2508.14588): This paper introduces HistAug, a controllable feature space augmentation for patch features, to overcome the challenge of heavy computational cost in patch image augmentation as well as the challenge of preserving the semantic information during feature space augmentation.<br>
   Tags: task: `generation`; topic: `mil`, `generative_model`, `efficient_wsi`
10. [ModalTune: Fine-Tuning Slide-Level Foundation Models with Multi-Modal Information for Multi-task Learning in Digital Pathology](https://arxiv.org/abs/2503.17564): This paper proposes ModalTune, a fine-tuning framework that adds modal adapters to frozen slide-level foundation models and uses LLM-encoded label text to share semantics across tasks, modalities, and cancer types, addressing underused cross-task and cross-modal information in survival and subtype prediction.<br>
   Tags: task: `classification`, `survival`; topic: `foundation_model`

### ICML 2025
1. [Scalable Generation of Spatial Transcriptomics from Histology Images via Whole-Slide Flow Matching](https://icml.cc/virtual/2025/poster/45412): This paper proposes STFlow, a flow-matching generative model that predicts whole-slide spatial transcriptomics by modeling the joint gene-expression distribution and using local spatial attention, addressing independent spot prediction and memory constraints in ST-from-histology generation.<br>
   Tags: task: `generation`, `molecular`; topic: `multi_omics`, `generative_model`, `efficient_wsi`
2. [Distributed Parallel Gradient Stacking (DPGS): Solving Whole Slide Image Stacking Challenge in Multi-Instance Learning](https://icml.cc/virtual/2025/poster/43811): This paper introduces Distributed Parallel Gradient Stacking with Deep Model-Gradient Compression to solve the non-stackable data problem in MIL where varying patch counts across WSIs prevent efficient batch processing.<br>
   Tags: task: `classification`; topic: `mil`, `efficient_wsi`
3. [L-Diffusion: Laplace Diffusion for Efficient Pathology Image Segmentation](https://icml.cc/virtual/2025/poster/46562): This paper introduces a diffusion model using multiple Laplace distributions (instead of Gaussian) combined with contrastive learning for pixel-wise feature refinement to solve the challenge of segmenting rare cell and tissue types in pathology images with limited annotations.<br>
   Tags: task: `segmentation`; topic: `generative_model`
4. [Do Multiple Instance Learning Models Transfer?](https://icml.cc/virtual/2025/poster/44403): This paper systematically studies MIL transfer learning by evaluating pretrained MIL models across tissue subtyping, cancer grading, and molecular subtype tasks, showing when supervised MIL pretraining improves data-scarce computational pathology instead of training from scratch.<br>
   Tags: task: `classification`; topic: `mil`
5. [How Effective Can Dropout Be in Multiple Instance Learning?](https://icml.cc/virtual/2025/poster/43917): This paper introduces MIL-Dropout that systematically drops top-k most important instances to address noisy feature embeddings and weak supervision in WSI classification, demonstrating improved generalization across five MIL benchmarks with negligible computational cost.<br>
   Tags: task: `classification`; topic: `mil`

### CVPR 2025
1. [FOCUS: Knowledge-enhanced Adaptive Visual Compression for Few-shot Whole Slide Image Classification](https://openaccess.thecvf.com/content/CVPR2025/html/Guo_FOCUS_Knowledge-enhanced_Adaptive_Visual_Compression_for_Few-shot_Whole_Slide_Image_CVPR_2025_paper.html): This paper introduces knowledge-enhanced adaptive visual compression with language prompts to solve the challenge of few-shot WSI classification with limited training data and vast irrelevant patches, achieving superior performance on cancer diagnosis by prioritizing diagnostically relevant regions through pathology foundation models.<br>
   Tags: task: `classification`; topic: `foundation_model`, `vision_language`, `efficient_wsi`
2. [Distilled Prompt Learning for Incomplete Multimodal Survival Prediction](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_Distilled_Prompt_Learning_for_Incomplete_Multimodal_Survival_Prediction_CVPR_2025_paper.html): This paper introduces a two-stage prompting framework (unimodal and multimodal) to solve the challenge of incomplete multimodal data collection in survival prediction, enabling inference of missing modality information from available ones.<br>
   Tags: task: `survival`; topic: `vision_language`, `multi_omics`
3. [Fast and Accurate Gigapixel Pathological Image Classification with Hierarchical Distillation Multi-Instance Learning](https://openaccess.thecvf.com/content/CVPR2025/html/Dong_Fast_and_Accurate_Gigapixel_Pathological_Image_Classification_with_Hierarchical_Distillation_CVPR_2025_paper.html): This paper proposes HDMIL, which trains high-resolution DMIN attention masks to supervise a lightweight low-resolution pre-screening network and adds a Chebyshev-polynomial KAN classifier, reducing WSI inference cost by filtering irrelevant regions while preserving classification accuracy.<br>
   Tags: task: `classification`; topic: `mil`, `efficient_wsi`
4. [SlideChat: A Large Vision-Language Assistant for Whole-Slide Pathology Image Understanding](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_SlideChat_A_Large_Vision-Language_Assistant_for_Whole-Slide_Pathology_Image_Understanding_CVPR_2025_paper.html): This paper introduces SlideChat, the first vision-language assistant capable of understanding gigapixel WSIs, supported by the SlideInstruction dataset (4.2K captions, 176K VQA pairs) and SlideBench benchmark, to solve the challenge of existing MLLMs being limited to patch-level analysis without WSI-level contextual understanding.<br>
   Tags: task: `language`, `benchmark`; topic: `foundation_model`, `vision_language`
5. [2DMamba: Efficient State Space Model for Image Representation with Applications on Giga-Pixel Whole Slide Image Classification](https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_2DMamba_Efficient_State_Space_Model_for_Image_Representation_with_Applications_CVPR_2025_paper.html): This paper introduces 2DMamba, a 2D selective state-space framework with a hardware-aware operator that preserves image spatial structure while keeping efficient long-context modeling, addressing transformer cost and 1D Mamba spatial mismatch for WSI classification and survival analysis.<br>
   Tags: task: `classification`, `survival`; topic: `efficient_wsi`
6. [CPath-Omni: A Unified Multimodal Foundation Model for Patch and Whole Slide Image Analysis in Computational Pathology](https://openaccess.thecvf.com/content/CVPR2025/html/Sun_CPath-Omni_A_Unified_Multimodal_Foundation_Model_for_Patch_and_Whole_CVPR_2025_paper.html): This paper introduces CPath-Omni, a 15B pathology LMM that unifies patch- and WSI-level classification, VQA, captioning, and visual referring, with a specialized CPath-CLIP visual processor to reduce fragmentation between separate patch and slide models.<br>
   Tags: task: `classification`, `language`; topic: `foundation_model`, `vision_language`
7. [MERGE: Multi-faceted Hierarchical Graph-based GNN for Gene Expression Prediction from Whole Slide Histopathology Images](https://openaccess.thecvf.com/content/CVPR2025/html/Ganguly_MERGE_Multi-faceted_Hierarchical_Graph-based_GNN_for_Gene_Expression_Prediction_from_CVPR_2025_paper.html): This paper proposes MERGE, a hierarchical graph neural network that clusters patches by spatial and morphological features and connects intra- and inter-cluster tissue regions to improve WSI-based gene-expression prediction while using gene-aware smoothing to reduce ST artifacts.<br>
   Tags: task: `molecular`; topic: `multi_omics`
8. [HistoFS: Non-IID Histopathologic Whole Slide Image Classification via Federated Style Transfer with RoI-Preserving](https://openaccess.thecvf.com/content/CVPR2025/html/Raswa_HistoFS_Non-IID_Histopathologic_Whole_Slide_Image_Classification_via_Federated_Style_CVPR_2025_paper.html): This paper introduces HistoFS, which incorporates a pseudo-bag style and an authenticity module so the model can learn from multiple centers while maintaining essential RoIs, addressing the non-IID challenge across centers.<br>
   Tags: task: `classification`; topic: `mil`
9. [M3amba: Memory Mamba is All You Need for Whole Slide Image Classification](https://openaccess.thecvf.com/content/CVPR2025/html/Zheng_M3amba_Memory_Mamba_is_All_You_Need_for_Whole_Slide_CVPR_2025_paper.html): This paper proposes a memory-driven Mamba framework that fully explores the global latent relations among instances, mitigating both the contextual forgetting issue and the failure to capture global context in WSI that vanilla Mamba has.<br>
   Tags: task: `classification`; topic: `mil`, `efficient_wsi`
10. [Advancing Multiple Instance Learning with Continual Learning for Whole Slide Imaging](https://openaccess.thecvf.com/content/CVPR2025/html/Li_Advancing_Multiple_Instance_Learning_with_Continual_Learning_for_Whole_Slide_CVPR_2025_paper.html): This paper proposes Attention Knowledge Distillation and the Pseudo-Bag Memory Pool to supplement the current continual learning framework and mitigate catastrophic forgetting, mainly in the attention layer of the MIL model.<br>
   Tags: task: `classification`; topic: `mil`
11. [WISE: A Framework for Gigapixel Whole-Slide-Image Lossless Compression](https://openaccess.thecvf.com/content/CVPR2025/html/Mao_WISE_A_Framework_for_Gigapixel_Whole-Slide-Image_Lossless_Compression_CVPR_2025_paper.html): This paper proposes WISE as a lossless compression method that employs a hierarchical encoding strategy to extract effective bits, reducing the entropy of the image and then adopting a dictionary-based method to handle the irregular frequency patterns to mitigate the storage challenge of the gigapixel WSIs.<br>
   Tags: task: `compression`; topic: `efficient_wsi`
12. [MExD: An Expert-Infused Diffusion Model for Whole-Slide Image Classification](https://openaccess.thecvf.com/content/CVPR2025/html/Zhao_MExD_An_Expert-Infused_Diffusion_Model_for_Whole-Slide_Image_Classification_CVPR_2025_paper.html): This paper proposes MExD, an expert-infused diffusion model that uses an MoE aggregator to rebalance and denoise patch features, then generates WSI class distributions with a diffusion process to address noisy, imbalanced feature aggregation in WSI classification.<br>
   Tags: task: `classification`; topic: `generative_model`
13. [Learning Heterogeneous Tissues with Mixture of Experts for Gigapixel Whole Slide Images](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_Learning_Heterogeneous_Tissues_with_Mixture_of_Experts_for_Gigapixel_Whole_CVPR_2025_paper.html): This paper proposes a plug-and-play Pathology-Aware Mixture-of-Experts module to learn pathology-specific information based on an MoE structure and discard patches that none of the experts prioritize, addressing complex pathological tissue environments and the absence of target-driven domain knowledge.<br>
   Tags: task: `survival`; topic: `mil`
14. [Unsupervised Foundation Model-Agnostic Slide-Level Representation Learning](https://openaccess.thecvf.com/content/CVPR2025/html/Lenz_Unsupervised_Foundation_Model-Agnostic_Slide-Level_Representation_Learning_CVPR_2025_paper.html): This paper proposes a self-supervised method for single-modality slide-level aggregator pretraining, using features from different foundation models and patch configurations for contrastive learning without requiring multimodal data or multiview augmentation.<br>
   Tags: task: `classification`; topic: `foundation_model`
15. [Robust Multimodal Survival Prediction with Conditional Latent Differentiation Variational AutoEncoder](https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_Robust_Multimodal_Survival_Prediction_with_Conditional_Latent_Differentiation_Variational_AutoEncoder_CVPR_2025_paper.html): This paper proposes a Conditional Latent Differentiation Variational AutoEncoder for robust multimodal survival prediction that compresses gigapixel WSIs and generates genomic embeddings with diverse biological functions, enabling effective prediction even when genomic data is missing.<br>
   Tags: task: `survival`; topic: `multi_omics`, `generative_model`
16. [BioX-CPath: Biologically-driven Explainable Diagnostics for Multistain IHC Computational Pathology](https://openaccess.thecvf.com/content/CVPR2025/html/Gallagher-Syed_BioX-CPath_Biologically-driven_Explainable_Diagnostics_for_Multistain_IHC_Computational_Pathology_CVPR_2025_paper.html): This paper introduces BioX-CPath, an explainable graph neural network for multistain IHC WSI classification that uses Stain-Aware Attention Pooling to create patient embeddings and expose stain attention and interactions, addressing biological interpretability in computational pathology.<br>
   Tags: task: `classification`; topic: `mil`
17. [Multi-Resolution Pathology-Language Pre-training Model with Text-Guided Visual Representation](https://openaccess.thecvf.com/content/CVPR2025/html/Albastaki_Multi-Resolution_Pathology-Language_Pre-training_Model_with_Text-Guided_Visual_Representation_CVPR_2025_paper.html): This paper proposes a multi-resolution pathology-language pre-training model that aligns visual and textual features across multiple magnification levels to address the challenge of single-resolution VLMs failing to capture both contextual overview and cellular details.<br>
   Tags: task: `classification`, `survival`; topic: `foundation_model`, `vision_language`
<!-- END GENERATED SECTION: curated_papers -->

</details>

<!-- BEGIN GENERATED SECTION: resources -->
<!-- Generated from data/resources.json. Do not edit this section directly. -->
## 🔧 Useful Toolboxes

### WSI I/O, Visualization, and Annotation
1. [OpenSlide](https://openslide.org): The foundational C library and Python interface for reading many WSI formats.
2. [QuPath](https://qupath.github.io): Open-source software for WSI visualization, annotation, and bioimage analysis.
3. [ASAP](https://computationalpathologygroup.github.io/ASAP/): A fast WSI viewer with annotation tools and support for visualizing algorithm outputs.
4. [SlideIO](https://www.slideio.com/): A Python module for reading whole slides and slide regions across multiple microscopy formats.
5. [large_image](https://girder.github.io/large_image/): A tile-source library for serving and processing large images, including WSI-style tiled access.
6. [paquo](https://paquo.readthedocs.io/): A Python interface for interacting with QuPath projects and annotations.
7. [ASlide](https://github.com/MrPeterJin/ASlide/): An integrated pathology image reading library with broad format support.
8. [SlideViewer](https://github.com/ounme/slideviewer): A Python desktop viewer for whole-slide images with annotation tools, vector tile rendering, and a pixel classifier.

### Preprocessing, QC, and Image Analysis
1. [histolab](https://github.com/histolab/histolab): A digital pathology image-processing library for WSI tiling and tissue-aware preprocessing.
2. [HistoQC](https://github.com/choosehappy/HistoQC): An open-source quality-control tool for detecting artifacts and quantifying slide quality.
3. [HistomicsTK](https://github.com/DigitalSlideArchive/HistomicsTK): A Python toolkit for pathology image analysis algorithms in the Digital Slide Archive ecosystem.
4. [SliDL](https://github.com/markowetzlab/slidl): A toolbox for WSI preprocessing workflows in deep learning, including tiling and artifact/background filtering.
5. [PathML](https://pathml.org/): A Python toolbox for computational pathology workflows over high-resolution pathology images.

### Modeling and End-to-End Pipelines
1. [CLAM](https://github.com/mahmoodlab/CLAM): A WSI pipeline for patching, feature extraction, MIL training, and heatmap visualization.
2. [Trident](https://github.com/mahmoodlab/trident): A foundation-model-oriented WSI processing toolkit from Mahmood Lab.
3. [TIAToolbox](https://tia-toolbox.readthedocs.io/en/latest/): An end-to-end PyTorch toolkit for WSI reading, preprocessing, modeling, and visualization.
4. [Slideflow](https://slideflow.dev/): A Python package for building and evaluating deep learning models for digital pathology.

## 📊 Datasets

### Public WSI Cohorts
1. [GDC Data Portal](https://portal.gdc.cancer.gov/): Access to cancer study data, including TCGA and CPTAC tissue slide images where available.
2. [TCGA](https://www.cancer.gov/about-nci/organization/ccg/research/structural-genomics/tcga): A landmark cancer genomics program with diagnostic slide images accessible through the GDC ecosystem.
3. [GTEx Histology Viewer](https://gtexportal.org/home/histologyPage): Histology images from the Genotype-Tissue Expression project across normal human tissues.
4. [HEST-1k](https://github.com/mahmoodlab/HEST): Paired histology and spatial transcriptomics data with an accompanying HEST library and benchmark.

### Challenge and Task-Specific WSI Datasets
1. [Camelyon16](https://camelyon16.grand-challenge.org): H&amp;E lymph-node WSIs for breast cancer metastasis detection.
2. [Camelyon17](https://camelyon17.grand-challenge.org): Multi-center H&amp;E lymph-node WSIs for breast cancer metastasis detection and classification.
3. [PANDA](https://www.kaggle.com/competitions/prostate-cancer-grade-assessment): Prostate biopsy WSIs for Gleason grading and prostate cancer grade assessment.
4. [BRACS](https://www.bracs.icar.cnr.it): Breast carcinoma subtyping data with labeled WSIs and labeled ROIs.
5. [BCNB](https://bcnb.grand-challenge.org/): Early breast cancer core-needle biopsy WSIs with clinical variables and pathologist annotations.
6. [PAIP2021](https://paip2021.grand-challenge.org): Multi-organ WSIs for perineural invasion detection in colon, prostate, and pancreatobiliary cancers.
7. [TUPAC16](https://tupac.grand-challenge.org/): Breast cancer WSIs for tumor proliferation assessment.
8. [TIGER](https://tiger.grand-challenge.org/): Breast cancer WSIs for tumor-infiltrating lymphocyte assessment.
9. [ACROBAT](https://acrobat.grand-challenge.org/overview/): Multi-stain breast cancer WSIs for WSI registration.
10. [HEROHE](https://ecdp2020.grand-challenge.org/Dataset/): H&amp;E breast cancer WSIs for HER2-status prediction.
11. [BreastPathQ](https://breastpathq.grand-challenge.org/): Breast cancer H&amp;E WSI-derived data for tumor cellularity assessment.

### Multimodal and Image-Text Pathology Datasets
1. [Quilt-1M](https://github.com/wisdomikezogwo/quilt1m): A histopathology image-text dataset with paired image-text samples curated from educational and web sources.
2. [OpenPath](https://www.nature.com/articles/s41591-023-02504-3): Pathology image-text pairs curated from public medical social-media content for PLIP pretraining.
3. [PathGen-1.6M](https://huggingface.co/datasets/jamessyx/PathGen): A pathology image-caption dataset generated through a multi-agent collaboration pipeline.

## 🏆 Benchmarks

### Pathology Foundation Model and MIL Benchmarks
1. [Patho-Bench](https://github.com/mahmoodlab/Patho-Bench): A standardized benchmark library for computational pathology foundation models.
2. [HEST-Benchmark](https://github.com/mahmoodlab/HEST): A benchmark for evaluating pathology foundation models on gene-expression prediction from histology.
3. [PathBench-MIL](https://github.com/Sbrussee/PathBench-MIL): A benchmarking and AutoML framework for multiple-instance learning pipelines in histopathology.
4. [THUNDER](https://mics-lab.github.io/thunder/): A tile-level histopathology benchmark for comparing pathology foundation models across downstream performance, feature space, robustness, and uncertainty.
5. [eva](https://kaiko-ai.github.io/eva/): An open-source evaluation framework and public leaderboard for oncology and pathology foundation models.
6. [PLISM benchmark](https://github.com/owkin/plism-benchmark): A robustness benchmark for pathology foundation models on the PLISM dataset.
7. [PathBench (Clinical PFM)](https://birkhoffkiki.github.io/PathBench/): A multi-task, multi-organ clinical benchmark and leaderboard for real-world pathology foundation model evaluation.

### WSI Vision-Language and Multimodal Benchmarks
1. [WSI-Bench](https://github.com/XinhengLyu/WSI-LLaVA): A morphology-aware benchmark for gigapixel WSI understanding and VQA.
2. [SlideBench](https://github.com/uni-medical/SlideChat): A WSI multimodal benchmark released with SlideChat for captioning, report, and closed-form VQA tasks.
3. [PathMMU](https://github.com/PathMMU-Benchmark/PathMMU): An expert-validated pathology multimodal understanding and reasoning benchmark.
4. [PathBench (LMM)](https://github.com/superjamessyx/PathBench): A patch- and WSI-level pathology large multimodal model benchmark with PatchVQA, WSICap, and WSIVQA subsets.
5. [HistoVL](https://arxiv.org/abs/2503.12990): A holistic histopathology vision-language benchmark spanning many organs, cancer types, cohorts, and acquisition tools.
6. [DALPHIN](https://www.computationalpathologygroup.eu/projects/dalphin/): A multicentric pathology AI copilot and VQA benchmark built from histopathology images derived from whole-slide cases.
7. [REG2 / REG2026](https://reg2026.grand-challenge.org/): A WSI pathology report-generation and diagnostic-reasoning challenge using paired slide and reasoning data.

### Dense Prediction and Cell Benchmarks
1. [PFM-DenseBench](https://m4a1tastegood.github.io/PFM-DenseBench/): A large-scale dense-prediction benchmark evaluating pathology foundation models across segmentation datasets and adaptation strategies.
2. [PathoCellBench](https://papers.miccai.org/miccai-2025/0670-Paper4441.html): A cell-phenotyping benchmark for pathology foundation models on H&amp;E histopathology images.
3. [BCSS](https://bcsegmentation.grand-challenge.org/): A breast cancer semantic segmentation benchmark with tissue-region annotations from H&amp;E whole-slide images.
4. [MIDOG](https://midog2025.grand-challenge.org/): A mitosis detection and atypical mitosis classification benchmark focused on domain generalization in histopathology.
5. [OCELOT](https://ocelot2023.grand-challenge.org/): A cell detection benchmark using paired cell-level and tissue-level histopathology annotations to study cell-tissue interaction.

### Challenge Benchmarks and Leaderboards
1. [Camelyon16](https://camelyon16.grand-challenge.org): Breast cancer lymph-node metastasis detection challenge.
2. [Camelyon17](https://camelyon17.grand-challenge.org): Multi-center breast cancer lymph-node metastasis challenge.
3. [PANDA](https://www.kaggle.com/competitions/prostate-cancer-grade-assessment): Prostate cancer grade-assessment competition.
4. [PAIP2019](https://paip2019.grand-challenge.org/): Liver cancer WSI segmentation and viable tumor burden estimation challenge.
5. [PAIP2021](https://paip2021.grand-challenge.org): Perineural invasion detection challenge across multiple organ cancers.
6. [TIGER](https://tiger.grand-challenge.org): Tumor-infiltrating lymphocyte assessment challenge in breast cancer.
7. [ACROBAT](https://acrobat.grand-challenge.org/overview/): WSI registration challenge for differently stained breast cancer tissue sections.
8. [HEROHE](https://ecdp2020.grand-challenge.org/): HER2-status prediction challenge from H&amp;E breast cancer WSIs.
9. [TUPAC16](https://tupac.grand-challenge.org/): Breast tumor proliferation assessment challenge from whole-slide images.
10. [BreastPathQ](https://breastpathq.grand-challenge.org/): Breast cancer cellularity estimation challenge using H&amp;E whole-slide image-derived data.
11. [ACDC@LungHP](https://acdc-lunghp.grand-challenge.org/): Automatic cancer detection and classification benchmark for whole-slide lung histopathology.
12. [DigestPath2019](https://digestpath2019.grand-challenge.org/): Digestive-system pathology detection and segmentation challenge.
13. [ANHIR](https://anhir.grand-challenge.org/): Automatic non-rigid histological image registration benchmark for differently stained tissue sections.
<!-- END GENERATED SECTION: resources -->

## 📄 Citation
If you find this repository useful, please cite our work:

```
@inproceedings{ijcai2025p1193,
  title={A Survey of Pathology Foundation Model: Progress and Future Directions},
  author={Xiong, Conghao and Chen, Hao and Sung, Joseph J. Y.},
  booktitle={Proceedings of the Thirty-Fourth International Joint Conference on Artificial Intelligence, IJCAI-25},
  pages={10751--10760},
  year={2025},
  month={8},
  note={Survey Track},
  doi={10.24963/ijcai.2025/1193},
  url={https://doi.org/10.24963/ijcai.2025/1193}
}
```
