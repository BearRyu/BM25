# 한국어 LaTeX 원고

[편집 가능한 원본](main.tex)

Overleaf에 원본을 업로드하고 **Main document**를 `main.tex`, **Compiler**를 **XeLaTeX**로 설정한다. 본문·수식·표는 한 파일에 들어 있다. 저자명과 소속을 표시하려면 원본 상단의 `\newcommand{\paperauthor}{}`에서 마지막 중괄호 안에 입력한다.

TeX Live에서 `paper/latex` 폴더로 이동한 뒤 `latexmk -xelatex main.tex`를 실행한다. Tectonic으로는 `tectonic main.tex`를 사용할 수 있다. 첫 실행 시 표준 TeX 번들을 내려받을 수 있다. 한글 글꼴은 환경에 따라 Noto Serif CJK KR, UnBatang, 맑은 고딕 순서로 선택한다.
