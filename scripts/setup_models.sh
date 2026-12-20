#!/usr/bin/env bash
# Download the pretrained roboflow/sports soccer models and sample broadcast clips.
# Sources: https://github.com/roboflow/sports/blob/main/examples/soccer/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models data

gdown -O models/football-ball-detection.pt   "https://drive.google.com/uc?id=1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V"
gdown -O models/football-player-detection.pt "https://drive.google.com/uc?id=17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q"
gdown -O models/football-pitch-detection.pt  "https://drive.google.com/uc?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf"

if [[ "${1:-}" != "--no-videos" ]]; then
  gdown -O data/0bfacc_0.mp4 "https://drive.google.com/uc?id=12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF"
  gdown -O data/2e57b9_0.mp4 "https://drive.google.com/uc?id=19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf"
  gdown -O data/08fd33_0.mp4 "https://drive.google.com/uc?id=1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-"
fi
echo "models in ./models, clips in ./data"
