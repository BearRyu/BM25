# 한국어 LaTeX 원고

[편집 가능한 원본](main.tex)

Overleaf에서 **New Project → Upload Project**를 선택해 ZIP을 올린 뒤 **Recompile**을 누른다. 문서 파일은 `main.tex`이며, 기본 **pdfLaTeX**에서는 ko.TeX로 한글을 조판한다.

기존 XeLaTeX 전용 원고에서 `Fatal Package fontspec Error`가 나오면 왼쪽 아래 **⚙ Settings → Compiler → Compiler**에서 **XeLaTeX**를 고르고 **Recompile**을 누른다. 새 원고도 XeLaTeX를 지원한다. 이 경우 Overleaf에서 기본 본문은 Noto Serif CJK KR, 제목은 Noto Sans CJK KR로 조판한다.

저자명과 소속은 원본 상단 `\newcommand{\paperauthor}{}`의 마지막 중괄호에 입력한다. 로컬 TeX Live에서는 한글 언어 패키지를 설치하고 `latexmk -pdf main.tex` 또는 `latexmk -xelatex main.tex`를 실행한다.
