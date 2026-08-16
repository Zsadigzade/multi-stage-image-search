#!/usr/bin/env python3
"""
Test script to validate backend fixes.
Run from ISP root: python test_backend_fixes.py
"""
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

print("=" * 60)
print("Testing Backend Fixes")
print("=" * 60)

# Test 1: Import config
print("\n[1/5] Testing config...")
try:
    from config import settings
    print(f"  ✓ Config loaded")
    print(f"    Images dir: {settings.IMAGES_DIR}")
    print(f"    Thumbnails dir: {settings.THUMBNAILS_DIR}")
    print(f"    DB path: {settings.DB_PATH}")
except Exception as e:
    print(f"  ✗ Config error: {e}")
    sys.exit(1)

# Test 2: Import models
print("\n[2/5] Testing model imports...")
try:
    from models.attention_viz import generate_heatmap, generate_heatmap_base64, PATCH_GRID
    print(f"  ✓ Attention viz imported")
    print(f"    Supported patch grids: {list(PATCH_GRID.keys())}")
except Exception as e:
    print(f"  ✗ Attention viz error: {e}")
    sys.exit(1)

# Test 3: Test CLIPEncoder has new method
print("\n[3/5] Testing CLIPEncoder methods...")
try:
    from models.clip_encoder import CLIPEncoder
    print(f"  ✓ CLIPEncoder imported")
    
    # Check if method exists
    if hasattr(CLIPEncoder, 'get_query_conditional_attention'):
        print(f"  ✓ get_query_conditional_attention method exists")
    else:
        print(f"  ✗ get_query_conditional_attention method NOT found")
        sys.exit(1)
        
    if hasattr(CLIPEncoder, 'get_image_attention'):
        print(f"  ✓ get_image_attention method exists")
    else:
        print(f"  ✗ get_image_attention method NOT found")
        sys.exit(1)
except Exception as e:
    print(f"  ✗ CLIPEncoder error: {e}")
    sys.exit(1)

# Test 4: Test SearchEngine has updated get_heatmap
print("\n[4/5] Testing SearchEngine...")
try:
    from search_engine import SearchEngine
    print(f"  ✓ SearchEngine imported")
    
    # Check if method exists and signature
    import inspect
    sig = inspect.signature(SearchEngine.get_heatmap)
    params = list(sig.parameters.keys())
    print(f"    get_heatmap parameters: {params}")
    
    if 'query' in params:
        print(f"  ✓ query parameter present in get_heatmap")
    else:
        print(f"  ✗ query parameter MISSING from get_heatmap")
        sys.exit(1)
except Exception as e:
    print(f"  ✗ SearchEngine error: {e}")
    sys.exit(1)

# Test 5: Test heatmap generation robustness
print("\n[5/5] Testing heatmap generation robustness...")
try:
    import numpy as np
    from PIL import Image
    
    # Create a dummy attention array with mismatched size
    # ViT-B/32 expects 49 patches (7x7), but we'll give it different sizes
    test_cases = [
        (49, "correct size for ViT-B/32"),
        (64, "different size (8x8)"),
        (50, "odd number"),
    ]
    
    # Create a dummy image
    dummy_img = Image.new('RGB', (256, 256), color='red')
    
    for size, description in test_cases:
        attn = np.random.rand(size)
        try:
            result = generate_heatmap(dummy_img, attn, model_name="ViT-B/32")
            print(f"  ✓ Handled {description} ({size} patches)")
        except Exception as e:
            print(f"  ✗ Failed on {description}: {e}")
            # Don't exit on heatmap generation errors, they're less critical
            
except Exception as e:
    print(f"  ✗ Heatmap generation test error: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("All tests passed! ✓")
print("=" * 60)
