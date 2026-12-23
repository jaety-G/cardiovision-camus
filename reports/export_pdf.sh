#!/usr/bin/env bash
set -euo pipefail

HTML_LINUX="/home/ayu/bootcamp/reports/CardioVision_AI_Master_Report.html"
PDF_LINUX="/home/ayu/bootcamp/reports/CardioVision_AI_Master_Report.pdf"

# 1. Rebuild latest HTML (picks up latest Model 3 progress automatically)
python3 /home/ayu/bootcamp/reports/build_report.py

# 2. Stage HTML on native Windows path (avoids WSL UNC file:// quirks in headless Edge/Chrome)
WIN_TEMP_LINUX="/mnt/c/Users/AYU/AppData/Local/Temp"
WIN_DESKTOP_LINUX="/mnt/c/Users/AYU/Desktop"
mkdir -p "$WIN_TEMP_LINUX"
cp "$HTML_LINUX" "$WIN_TEMP_LINUX/CardioVision_AI_Master_Report.html"

WIN_HTML_URL="file:///C:/Users/AYU/AppData/Local/Temp/CardioVision_AI_Master_Report.html"
WIN_PDF_OUT="C:\\Users\\AYU\\AppData\\Local\\Temp\\CardioVision_AI_Master_Report.pdf"
PDF_TEMP_LINUX="$WIN_TEMP_LINUX/CardioVision_AI_Master_Report.pdf"

EDGE="/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
CHROME="/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"

if [ -x "$EDGE" ]; then
  BROWSER="$EDGE"
elif [ -x "$CHROME" ]; then
  BROWSER="$CHROME"
else
  echo "Edge/Chrome not found. Open $HTML_LINUX in browser -> Ctrl+P -> Save as PDF."
  exit 1
fi

echo "Exporting crisp 8-page A4 PDF (CPU-only, GPU untouched)..."
"$BROWSER" \
  --headless=new \
  --disable-gpu \
  --no-sandbox \
  --no-pdf-header-footer \
  --print-to-pdf="$WIN_PDF_OUT" \
  "$WIN_HTML_URL"

if [ -f "$PDF_TEMP_LINUX" ]; then
  cp "$PDF_TEMP_LINUX" "$PDF_LINUX"
  echo "Saved PDF -> $PDF_LINUX ($(du -h "$PDF_LINUX" | cut -f1))"
  if [ -d "$WIN_DESKTOP_LINUX" ]; then
    cp "$PDF_TEMP_LINUX" "$WIN_DESKTOP_LINUX/CardioVision_AI_Master_Report.pdf"
    echo "Copied to Windows Desktop -> C:\\Users\\AYU\\Desktop\\CardioVision_AI_Master_Report.pdf"
  fi
else
  echo "PDF export failed. Open $HTML_LINUX in browser -> Ctrl+P -> Save as PDF."
  exit 1
fi
