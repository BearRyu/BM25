# 한국어 LaTeX 원고

[완성 PDF](main.pdf) · [편집 가능한 원본](main.tex) · [주 실험 원자료](../../results/summary.csv) · [두 행 대조군 원자료](../controls/README.md) · [질의별 EDA](../../eda/README.md)

Overleaf에 원본을 업로드하고 **Main document**를 `main.tex`, **Compiler**를 **XeLaTeX**로 설정한다. 본문·수식·표·문헌은 한 파일에 들어 있다. 저자명과 소속을 표시하려면 원본 상단의 `\newcommand{\paperauthor}{}`에서 마지막 중괄호 안에 입력한다.

TeX Live에서 `paper/latex` 폴더로 이동한 뒤 `latexmk -xelatex main.tex`를 실행한다. Tectonic으로는 `tectonic main.tex`를 사용할 수 있다. 첫 실행 시 표준 TeX 번들을 내려받을 수 있다. 한글 글꼴은 환경에 따라 Noto Serif CJK KR, UnBatang, 맑은 고딕 순서로 선택한다.

표 1과 주 실험의 신뢰구간은 `results/summary.csv`와 `results/contrasts.csv`에 대응한다. 두 행 대조군 D는 동일한 후보·모델로 수행한 별도 세션의 사후 비교다. D와 B의 차이는 같은 보완 세션에서 계산한다. GPU 없이 저장된 순위와 평가 지표를 복원하는 명령은 저장소 루트 README에 있다.
