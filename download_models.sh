#!/usr/bin/env bash
# Download the entire yolotest folder from your public Drive

# install gdown if missing
pip install --quiet gdown

# fetch the folder
gdown --folder https://drive.google.com/drive/folders/1yPL6i7XtH8KUtSB0QECxNQGbdA8HcAHu -O yolotest
