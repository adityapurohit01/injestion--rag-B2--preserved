#!/usr/bin/env python3
"""
Quick test script to extract images ONLY (no VLM, no embeddings).
User can review the extracted images before running full pipeline.
"""

import os
import sys
import re
from typing import Optional

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fitz  # PyMuPDF

def extract_images_only(pdf_path: str, output_dir: str = "assets"):
    """Extract figures using strict caption detection + tight crop."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Clear existing
    for f in os.listdir(output_dir):
        os.remove(os.path.join(output_dir, f))
    
    pdf_doc = fitz.open(pdf_path)
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    
    print(f"Extracting figures from: {pdf_path}")
    print(f"Output directory: {output_dir}")
    print("-" * 50)
    
    fig_pattern = re.compile(r'Fig\.?\s*(\d+\.?\d*)', re.IGNORECASE)
    figures_extracted = 0
    
    for page_num in range(len(pdf_doc)):
        page = pdf_doc[page_num]
        
        # Find figure captions
        captions = []
        text_instances = page.search_for("Fig", flags=fitz.TEXT_PRESERVE_WHITESPACE)
        
        for inst in text_instances:
            surrounding_rect = fitz.Rect(
                inst.x0 - 10,
                inst.y0,
                inst.x0 + 150,
                inst.y1
            )
            
            surrounding_text = page.get_textbox(surrounding_rect).strip()
            match = fig_pattern.search(surrounding_text)
            
            if not match:
                continue
            
            # Strict validation
            if len(surrounding_text) > 80:
                continue  # Too long - inline reference
            
            if not surrounding_text.lower().startswith('fig'):
                continue  # Doesn't start with Fig
            
            captions.append({
                'number': match.group(1),
                'text': surrounding_text,
                'bbox': inst
            })
        
        # Deduplicate
        seen = set()
        unique_captions = []
        for c in captions:
            if c['number'] not in seen:
                seen.add(c['number'])
                unique_captions.append(c)
        
        if not unique_captions:
            continue
        
        print(f"\nPage {page_num + 1}: Found {len(unique_captions)} captions")
        
        for caption in unique_captions:
            # Detect visual zone
            page_height = page.rect.height
            page_width = page.rect.width
            caption_bbox = caption['bbox']
            
            # RESTRICTED search zone: 
            # - Vertical: up to 250px above caption
            # - Horizontal: near caption, not full page width
            caption_center_x = (caption_bbox.x0 + caption_bbox.x1) / 2
            search_left = max(0, caption_center_x - 250)
            search_right = min(page_width, caption_center_x + 250)
            search_top = max(0, caption_bbox.y0 - 250)
            search_bottom = caption_bbox.y0 - 2
            
            search_zone = fitz.Rect(search_left, search_top, search_right, search_bottom)
            
            visual_rects = []
            
            # Images
            for img in page.get_images():
                xref = img[0]
                for img_rect in page.get_image_rects(xref):
                    if search_zone.intersects(img_rect):
                        # FILTER OUT GIANT RECTS (page borders, backgrounds)
                        if img_rect.width > page_width * 0.7:
                            continue
                        if img_rect.height > page_height * 0.7:
                            continue
                        visual_rects.append(img_rect)
            
            # Drawings (vectors)
            for drawing in page.get_drawings():
                draw_rect = drawing.get("rect")
                if draw_rect and search_zone.intersects(draw_rect):
                    # Filter: too small (speckles)
                    if draw_rect.width < 20 or draw_rect.height < 20:
                        continue
                    # FILTER OUT GIANT RECTS (page borders, watermarks)
                    if draw_rect.width > page_width * 0.7:
                        continue
                    if draw_rect.height > page_height * 0.7:
                        continue
                    visual_rects.append(draw_rect)
            
            if not visual_rects:
                print(f"  ⚠ Fig {caption['number']}: No visuals found above caption")
                continue
            
            # Combine
            combined = visual_rects[0]
            for rect in visual_rects[1:]:
                combined = combined | rect
            
            # Include caption
            caption_extended = fitz.Rect(
                combined.x0,
                caption_bbox.y0,
                combined.x1,
                caption_bbox.y1 + 3
            )
            final_combined = combined | caption_extended
            
            # Padding
            padding = 8
            final_bbox = fitz.Rect(
                max(0, final_combined.x0 - padding),
                max(0, final_combined.y0 - padding),
                min(page_width, final_combined.x1 + padding),
                min(page_height, final_combined.y1 + padding)
            )
            
            # Render
            asset_id = f"{pdf_name}_fig_{caption['number'].replace('.', '_')}"
            image_path = os.path.join(output_dir, f"{asset_id}.png")
            
            pix = page.get_pixmap(clip=final_bbox, dpi=150)
            pix.save(image_path)
            
            figures_extracted += 1
            print(f"  ✓ Fig {caption['number']} -> {asset_id}.png ({final_bbox.width:.0f}x{final_bbox.height:.0f}px)")
    
    pdf_doc.close()
    
    print("\n" + "=" * 50)
    print(f"✓ Extracted {figures_extracted} figures to {output_dir}/")
    print("=" * 50)
    
    # List files
    print("\nExtracted files:")
    for f in sorted(os.listdir(output_dir)):
        size = os.path.getsize(os.path.join(output_dir, f))
        print(f"  {f} ({size/1024:.1f} KB)")


if __name__ == "__main__":
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "MATH_PDF.pdf"
    extract_images_only(pdf_path)
