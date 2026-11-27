TWPA paper revision package
===========================
revised_sections.tex   Paste-ready LaTeX for every section that changes. Each block says
                       WHERE it goes in your current PDF and whether to REPLACE / ADD / DELETE.
                       Lines starting with "% TODO" need your input (citations, GPU model, URLs).
tables.tex             11 new tables generated from your experiment CSVs (replace old Tables 4-12).
figs/*.pdf             5 vector figures for the paper (PNG copies for preview).
new_references.bib     BibTeX for the new citations (verify every field before submitting).
PREVIEW_...pdf         How the revised text + tables + figures look when compiled (article class).
make_paper_assets.py   Script that regenerated the tables/figures from the CSVs (for reproducibility).

Order: 1) Section VI datasets  2) Section V privacy  3) Section VII results + tables
       4) Sections III-IV edits  5) Abstract, Introduction, Conclusion  6) references, bios, header.
