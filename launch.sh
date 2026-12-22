#!/bin/bash
# 바로가기용 실행기. 로그: ~/.cache/jincheon_studio.log
cd "$(dirname "$(readlink -f "$0")")"
exec python3 app.py "$@" >> "$HOME/.cache/jincheon_studio.log" 2>&1
