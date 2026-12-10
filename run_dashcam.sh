#!/bin/bash
cd "/home/soham/projects/Dashcam_FInal_PI"
exec env PYTHONPATH=src QT_QPA_PLATFORM=xcb .venv/bin/python3 -m dashcam.app
