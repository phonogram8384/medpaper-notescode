# Medical Paper Notes & Code Reproductions

A curated, open-source repository of structured summaries, methodological breakdowns, and independent code reproductions for medical, clinical, and bioinformatics research papers.

---

## ⚠️ Medical & Clinical Disclaimer

**For Research and Educational Purposes Only.**  
The summaries, algorithms, statistical scripts, and models provided in this repository are strictly intended for academic study, peer learning, and technical benchmarking. **Nothing in this repository constitutes medical advice, clinical guidance, or a validated diagnostic/prognostic tool.** Do not use any code or interpretation herein for clinical decision-making or patient care.

---

## 📌 Reproduction Policy & Attribution

Many medical papers describe their methodology without releasing official source code. When working with such papers, this repository follows strict attribution and transparency standards:

1. **No Copyrighted PDFs or Figures:** Original paper PDFs and copyrighted figures are **not** hosted here. Each entry links directly to the publisher's DOI, PubMed, or preprint server. All summaries are written independently in original language.
2. **Unofficial Implementations:** Unless explicitly linked to an official repository, all code under `reproduction/` is an **independent, unofficial re-implementation** based on the methods described in the corresponding paper.
3. **Assumptions & Deviations:** Because papers frequently omit implementation details (e.g., hyperparameters, preprocessing steps, random seeds), any assumptions made during reproduction are explicitly documented in each paper's local `README.md`.
4. **Data Privacy:** No protected health information (PHI) or restricted clinical datasets are uploaded. Demonstrations rely exclusively on public benchmark datasets or synthetic dummy data.

---

## 📂 Repository Structure

```text
.
├── LICENSE
├── README.md
└── papers/
    └── YYYY-journal-short-title/
        ├── notes.md              # Background, methodology breakdown, limitations & takeaways
        ├── reproduction/         # Independent implementation (when official code is unavailable)
        │   ├── README.md         # Setup, dependencies, and notes on deviations from the paper
        │   ├── requirements.txt
        │   └── demo           # Minimal runnable example using public or synthetic data
        └── links.md              # DOI, PubMed/arXiv links, and official repo (if available)
