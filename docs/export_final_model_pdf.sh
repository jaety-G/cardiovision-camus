#!/usr/bin/env bash
set -euo pipefail

HTML_SRC="/home/ayu/bootcamp/docs/최종모델_요약설명서.html"
PDF_OUT="/home/ayu/bootcamp/docs/최종모델_요약설명서.pdf"
WIN_TEMP="/mnt/c/Users/AYU/AppData/Local/Temp"
WIN_DESKTOP="/mnt/c/Users/AYU/Desktop"

mkdir -p "$WIN_TEMP"
cp "$HTML_SRC" "$WIN_TEMP/CardioVision_Final_Model_Summary.html"

WIN_HTML_URL="file:///C:/Users/AYU/AppData/Local/Temp/CardioVision_Final_Model_Summary.html"
WIN_PDF_OUT="C:\\Users\\AYU\\AppData\\Local\\Temp\\CardioVision_Final_Model_Summary.pdf"
PDF_TEMP="$WIN_TEMP/CardioVision_Final_Model_Summary.pdf"

EDGE="/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
CHROME="/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"

if [ -x "$EDGE" ]; then
  BROWSER="$EDGE"
elif [ -x "$CHROME" ]; then
  BROWSER="$CHROME"
else
  cp "$HTML_SRC" "$WIN_DESKTOP/CardioVision_최종모델_요약설명서.html"
  echo "Browser headless not found. Copied HTML to Windows Desktop -> C:\\Users\\AYU\\Desktop\\CardioVision_최종모델_요약설명서.html"
  exit 0
fi

"$BROWSER" \
  --headless=new \
  --disable-gpu \
  --no-sandbox \
  --no-pdf-header-footer \
  --print-to-pdf="$WIN_PDF_OUT" \
  "$WIN_HTML_URL"

if [ -f "$PDF_TEMP" ]; then
  cp "$PDF_TEMP" "$PDF_OUT"
  echo "Saved PDF -> $PDF_OUT ($(du -h "$PDF_OUT" | cut -f1))"
  if [ -d "$WIN_DESKTOP" ]; then
    cp "$PDF_TEMP" "$WIN_DESKTOP/CardioVision_최종모델_요약설명서.pdf"
    cp "$HTML_SRC" "$WIN_DESKTOP/CardioVision_최종모델_요약설명서.html"
    echo "Copied to Windows Desktop:"
    echo "  - C:\\Users\\AYU\\Desktop\\CardioVision_최종모델_요약설명서.pdf"
    echo "  - C:\\Users\\AYU\\Desktop\\CardioVision_최종모델_요약설명서.html"
  fi
fi
