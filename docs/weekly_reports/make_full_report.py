"""Full weekly report PDF = the submitted Report 4 PDF (title + Reports 1-4, pages 1-17) + Report 5 + Report 6
heading + references, numbered on from Report 4 (page 18, Table XXIV, Fig. 10).

The earlier reports' LaTeX lives only on Overleaf, so this joins PDFs. Report 5 is built from report_5.tex with the
look of the submitted PDF (Times, booktabs rules, caption below the table). On Overleaf the same result comes from
pasting report_5.tex in place of the empty "\\section{Weekly Report 5}" heading.

Report 6 (the final report) follows Report 5 in the same LaTeX run, then the references.

Usage (from docs/weekly_reports):  python make_full_report.py [submitted_report_4.pdf]
Output: weekly_report_6_full.pdf (Reports 1-6)
"""
import re
import subprocess
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
TECTONIC = r"E:\tools\tectonic\tectonic.exe"
PREV = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "weekly_report_4_submitted.pdf"
REPORTS = ["report_5", "report_6"]
REPORT4_PAGES = 17           # page 18 of the submitted PDF holds the empty Report 5/6 headings + references

REFS = r"""
\bibitem{crete} F.~Crete, T.~Dolmiere, P.~Ladret, and M.~Nicolas. The blur effect: Perception and estimation with a new no-reference perceptual blur metric. In \emph{Human Vision and Electronic Imaging XII}, volume 6492 of \emph{Proceedings of SPIE}, page 64920I, 2007.
\bibitem{fu} C.~Fu et al. Video-MME: The first-ever comprehensive evaluation benchmark of multi-modal LLMs in video analysis. \emph{arXiv preprint arXiv:2405.21075}, 2024.
\bibitem{goldman} E.~Goldman, R.~Herzig, A.~Eisenschtat, J.~Goldberger, and T.~Hassner. Precise detection in densely packed scenes. In \emph{Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)}, 2019.
\bibitem{jocher} G.~Jocher, A.~Chaurasia, and J.~Qiu. Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics, 2023.
\bibitem{li} B.~Li, Y.~Zhang, D.~Guo, R.~Zhang, F.~Li, H.~Zhang, K.~Zhang, Y.~Li, Z.~Liu, and C.~Li. LLaVA-OneVision: Easy visual task transfer. \emph{arXiv preprint arXiv:2408.03326}, 2024.
\bibitem{lin} B.~Lin, Y.~Ye, B.~Zhu, J.~Cui, M.~Ning, P.~Jin, and L.~Yuan. Video-LLaVA: Learning united visual representation by alignment before projection. In \emph{Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP)}, 2024.
\bibitem{liu} H.~Liu, C.~Li, Q.~Wu, and Y.~J. Lee. Visual instruction tuning. In \emph{Advances in Neural Information Processing Systems (NeurIPS)}, 2023.
\bibitem{pech} J.~L. Pech-Pacheco, G.~Crist\'obal, J.~Chamorro-Mart\'inez, and J.~Fern\'andez-Valdivia. Diatom autofocusing in brightfield microscopy: A comparative study. In \emph{Proceedings of the 15th International Conference on Pattern Recognition (ICPR)}, volume~3, pages 314--317, 2000.
\bibitem{radford} A.~Radford, J.~W. Kim, C.~Hallacy, A.~Ramesh, G.~Goh, S.~Agarwal, G.~Sastry, A.~Askell, P.~Mishkin, J.~Clark, G.~Krueger, and I.~Sutskever. Learning transferable visual models from natural language supervision. In \emph{Proceedings of the International Conference on Machine Learning (ICML)}, 2021.
\bibitem{rahman} P.~Rahmanzadehgervi, L.~Bolton, M.~R. Taesiri, and A.~T. Nguyen. Vision language models are blind. In \emph{Proceedings of the Asian Conference on Computer Vision (ACCV)}, 2024.
\bibitem{redmon} J.~Redmon, S.~Divvala, R.~Girshick, and A.~Farhadi. You only look once: Unified, real-time object detection. In \emph{Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)}, 2016.
\bibitem{wang} P.~Wang et al. Qwen2-VL: Enhancing vision-language model's perception of the world at any resolution. \emph{arXiv preprint arXiv:2409.12191}, 2024.
\bibitem{zauner} C.~Zauner. Implementation and benchmarking of perceptual image hash functions. Master's thesis, Upper Austria University of Applied Sciences, Hagenberg Campus, 2010.
"""


def styled(tex):
    """Caption below the table and booktabs rules, as in the submitted PDF."""
    def table(m):
        body = m.group(0)
        cap = re.search(r"\\caption\{.*?\}\n(\\label\{.*?\}\n)?", body, re.S)
        if cap:
            body = body.replace(cap.group(0), "")
            body = body.replace("\\end{tabular}\n", "\\end{tabular}\n" + cap.group(0), 1)
        tab = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", body, re.S).group(0)
        n = tab.count("\\hline")
        k = iter(range(n))
        new = re.sub(r"\\hline", lambda _: ["\\toprule", "\\midrule", "\\bottomrule"][
            0 if (i := next(k)) == 0 else 2 if i == n - 1 else 1], tab)
        return body.replace(tab, new)
    tex = re.sub(r"\\begin\{(table|figure)\}\[[^\]]*\]", r"\\begin{\1}[H]", tex)   # in the text flow
    return re.sub(r"\\begin\{table\}.*?\\end\{table\}", table, tex, flags=re.S)


def main():
    prev = pymupdf.open(PREV)
    first = 1 + REPORT4_PAGES
    n_tab = len(set(re.findall(r"TABLE ([IVXLC]+)\n", "".join(p.get_text() for p in prev))))
    n_fig = len(set(re.findall(r"Fig\. (\d+)\.", "".join(p.get_text() for p in prev))))
    for r in REPORTS:
        (HERE / f"{r}_styled.tex").write_text(styled((HERE / f"{r}.tex").read_text(encoding="utf-8")),
                                              encoding="utf-8")
    inputs = "\n".join(f"\\input{{{r}_styled}}" for r in REPORTS)
    (HERE / "full6.tex").write_text(rf"""\documentclass[journal,onecolumn]{{IEEEtran}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{float}}
\usepackage{{url}}
\usepackage{{newtxtext,newtxmath}}
\usepackage{{xcolor}}
\newcommand{{\TODO}}[1]{{\textcolor{{red}}{{[#1]}}}}
\begin{{document}}
\setcounter{{page}}{{{first}}}
\setcounter{{section}}{{4}}
\setcounter{{table}}{{{n_tab}}}
\setcounter{{figure}}{{{n_fig}}}
{inputs}
\begin{{thebibliography}}{{99}}
{REFS}
\end{{thebibliography}}
\end{{document}}
""", encoding="utf-8")
    subprocess.run([TECTONIC, "full6.tex"], cwd=HERE, check=True)
    out = pymupdf.open()
    out.insert_pdf(prev, to_page=REPORT4_PAGES - 1)
    out.insert_pdf(pymupdf.open(HERE / "full6.pdf"))
    out.save(HERE / "weekly_report_6_full.pdf", garbage=3, deflate=True)
    print(f"tables before: {n_tab}, figures before: {n_fig}; {out.page_count} pages -> weekly_report_6_full.pdf")


if __name__ == "__main__":
    main()
