# AI Product Imagery Backend

This FastAPI backend processes YouTube videos and product images to generate high-quality e-commerce product imagery.

## Features
- Download YouTube videos and extract frames.
- Automatic frame scoring based on sharpness, exposure, motion, and subject centering.
- Product segmentation using `rembg` or YOLOv8.
- Image enhancement with local processing and Gemini AI.
- Serve images via FastAPI static files.

